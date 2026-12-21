"""Run the validation-based CNN10 reproduction on UrbanSound8K."""

import json
import os
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "original"
sys.path.insert(0, str(ORIGINAL))

from models.panns import Cnn10, Mixup
from optimizer.ralamb import Ralamb
from src.data.datasets import make_mel_loader
from src.data.splits import FoldSplit, load_metadata, make_fold_split
from src.training.checkpoint import (
    atomic_torch_save,
    capture_optimizer_state,
    compatible_lookahead,
    random_states,
    restore_optimizer_state,
    restore_random_states,
)
from src.training.fit import evaluate_batches, train_epoch
from src.training.reproducibility import environment_text, seed_everything


def save_predictions(
    destination: Path,
    metadata: pd.DataFrame,
    result: dict,
    split: FoldSplit,
    config: dict,
    repeat_index: int,
    fold: int,
    train_seed: int,
    split_seed: int,
) -> None:
    indices = result["source_indices"]
    rows = metadata.iloc[indices][["slice_file_name", "fsID", "classID", "class"]].copy()
    rows.insert(0, "source_index", indices)
    rows["experiment"] = config["experiment"]
    rows["protocol"] = config["protocol"]
    rows["repeat"] = repeat_index
    rows["fold"] = fold
    rows["train_seed"] = train_seed
    rows["split_seed"] = split_seed
    rows["y_true"] = result["targets"]
    rows["y_pred"] = result["predictions"]
    rows["correct"] = rows["y_true"] == rows["y_pred"]
    train_groups = set(metadata.iloc[split.train]["fsID"])
    validation_groups = set(metadata.iloc[split.validation]["fsID"])
    development_groups = set(metadata.iloc[split.development]["fsID"])
    rows["fsid_in_train"] = rows["fsID"].isin(train_groups)
    rows["fsid_in_validation"] = rows["fsID"].isin(validation_groups)
    rows["fsid_in_development"] = rows["fsID"].isin(development_groups)
    train_pairs = set(map(tuple, metadata.iloc[split.train][["fsID", "classID"]].to_numpy()))
    validation_pairs = set(
        map(tuple, metadata.iloc[split.validation][["fsID", "classID"]].to_numpy())
    )
    development_pairs = set(
        map(tuple, metadata.iloc[split.development][["fsID", "classID"]].to_numpy())
    )
    row_pairs = list(rows[["fsID", "classID"]].itertuples(index=False, name=None))
    rows["fsid_class_in_train"] = [pair in train_pairs for pair in row_pairs]
    rows["fsid_class_in_validation"] = [pair in validation_pairs for pair in row_pairs]
    rows["fsid_class_in_development"] = [pair in development_pairs for pair in row_pairs]
    for class_id in range(10):
        rows[f"probability_{class_id}"] = result["probabilities"][:, class_id]
    rows.to_csv(destination, index=False)


def run(config_path: str | Path, repeat_index: int, fold: int) -> Path:
    config_path = Path(config_path).resolve()
    with config_path.open() as file:
        config = yaml.safe_load(file)
    repeat = config["repeats"][repeat_index]
    train_seed = repeat["train_seed"]
    split_seed = repeat.get("split_seed", 0)
    validation_seed = train_seed + config["validation"]["seed_offset"]
    seed_everything(train_seed)

    data_dir = ROOT / config["data_dir"]
    metadata = load_metadata(data_dir)
    split = make_fold_split(
        metadata=metadata,
        protocol=config["protocol"],
        fold=fold,
        split_seed=split_seed,
        validation_fraction=config["validation"]["fraction_of_outer_train"],
        validation_seed=validation_seed,
    )
    output_dir = (
        ROOT
        / config["output_dir"]
        / f"repeat_{repeat_index:02d}"
        / f"fold_{fold:02d}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "run.json").exists():
        return output_dir
    split.to_frame(metadata).to_csv(output_dir / "split.csv", index=False)
    (output_dir / "split_audit.json").write_text(json.dumps(split.audit, indent=2) + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Cnn10(classes_num=10).to(device)
    mixup = Mixup(config["training"]["mixup_alpha"], random_seed=train_seed)
    base_optimizer = Ralamb(model.parameters(), lr=config["training"]["learning_rate"])
    optimizer = compatible_lookahead(
        base_optimizer,
        alpha=config["training"]["lookahead_alpha"],
        k=config["training"]["lookahead_k"],
    )
    loss_function = torch.nn.BCELoss(reduction="none")
    batch_size = config["training"]["batch_size"]
    num_workers = config["training"]["num_workers"]
    train_loader = make_mel_loader(
        metadata, split.train, data_dir, "urban", batch_size, True, num_workers, train_seed
    )
    validation_loader = make_mel_loader(
        metadata, split.validation, data_dir, "urban", batch_size, False, num_workers, validation_seed
    )
    test_loader = make_mel_loader(
        metadata, split.test, data_dir, "urban", batch_size, False, num_workers, validation_seed + fold
    )

    tracking_uri = (ROOT / config["mlflow"]["tracking_uri"]).resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    run_name = f"{config['experiment']}-r{repeat_index}-f{fold}-s{train_seed}"
    started = time.monotonic()
    with mlflow.start_run(run_name=run_name, tags={"original_commit": config["original_commit"]}):
        mlflow.log_params(
            {
                **{f"training.{key}": value for key, value in config["training"].items()},
                "protocol": config["protocol"],
                "repeat": repeat_index,
                "fold": fold,
                "train_seed": train_seed,
                "split_seed": split_seed,
                "validation_seed": validation_seed,
                "device": str(device),
            }
        )
        mlflow.log_params({f"audit.{key}": value for key, value in split.audit.items()})
        mlflow.log_artifact(str(config_path))
        mlflow.log_artifact(str(output_dir / "split.csv"))
        mlflow.log_artifact(str(output_dir / "split_audit.json"))

        best_accuracy = -np.inf
        best_epoch = 0
        best_checkpoint = None
        epochs_without_improvement = 0
        history = []
        start_epoch = 1
        previous_elapsed = 0.0
        resume_path = output_dir / "resume.pt"
        if resume_path.exists():
            resumed = torch.load(resume_path, map_location="cpu", weights_only=False)
            model.load_state_dict(resumed["model_state"])
            restore_optimizer_state(optimizer, resumed, resume_path)
            mixup.random_state.set_state(resumed["mixup_state"])
            train_loader.generator.set_state(resumed["train_generator_state"])
            restore_random_states(resumed["random_states"])
            best_accuracy = resumed["best_accuracy"]
            best_epoch = resumed["best_epoch"]
            best_checkpoint = resumed.get("best_checkpoint")
            if best_checkpoint is None:
                # Older runs stored the best model separately from the resume state.
                best_checkpoint = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=False)
                if best_checkpoint["epoch"] != best_epoch:
                    raise ValueError(f"Best checkpoint and resume epoch disagree in {output_dir}")
            epochs_without_improvement = resumed["epochs_without_improvement"]
            history = resumed["history"]
            start_epoch = resumed["epoch"] + 1
            previous_elapsed = resumed["elapsed_seconds"]
            print(f"Resuming after epoch {resumed['epoch']}", flush=True)
        last_epoch = config["training"]["max_epochs"]
        if epochs_without_improvement >= config["training"]["patience"]:
            last_epoch = start_epoch - 1
        for epoch in range(start_epoch, last_epoch + 1):
            train_loss = train_epoch(
                model, train_loader, device, loss_function, optimizer, mixup, 10
            )
            validation = evaluate_batches(model, validation_loader, device, loss_function, 10)
            epoch_metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["accuracy"],
                "validation_macro_f1": validation["macro_f1"],
            }
            history.append(epoch_metrics)
            mlflow.log_metrics(
                {key: value for key, value in epoch_metrics.items() if key != "epoch"},
                step=epoch,
            )

            if validation["accuracy"] > best_accuracy:
                best_accuracy = validation["accuracy"]
                best_epoch = epoch
                epochs_without_improvement = 0
                best_checkpoint = {
                    "model_state": {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in model.state_dict().items()
                    },
                    "epoch": epoch,
                    "validation_accuracy": validation["accuracy"],
                    "validation_macro_f1": validation["macro_f1"],
                    "train_seed": train_seed,
                    "split_seed": split_seed,
                    "fold": fold,
                    "config": config,
                }
            else:
                epochs_without_improvement += 1
            history_frame = pd.DataFrame(history)
            history_frame.to_csv(output_dir / "history.csv.tmp", index=False)
            os.replace(output_dir / "history.csv.tmp", output_dir / "history.csv")
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    **capture_optimizer_state(optimizer),
                    "mixup_state": mixup.random_state.get_state(),
                    "train_generator_state": train_loader.generator.get_state(),
                    "random_states": random_states(),
                    "best_accuracy": best_accuracy,
                    "best_epoch": best_epoch,
                    "best_checkpoint": best_checkpoint,
                    "epochs_without_improvement": epochs_without_improvement,
                    "history": history,
                    "elapsed_seconds": previous_elapsed + time.monotonic() - started,
                },
                resume_path,
            )
            if epochs_without_improvement >= config["training"]["patience"]:
                break

        if best_checkpoint is None:
            raise RuntimeError(f"No best checkpoint for {run_name}")
        atomic_torch_save(best_checkpoint, output_dir / "best.pt")
        model.load_state_dict(best_checkpoint["model_state"])
        test = evaluate_batches(model, test_loader, device, loss_function, 10)
        save_predictions(
            output_dir / "predictions.csv",
            metadata,
            test,
            split,
            config,
            repeat_index,
            fold,
            train_seed,
            split_seed,
        )
        history_frame = pd.DataFrame(history)
        history_frame.to_csv(output_dir / "history.csv", index=False)
        (output_dir / "environment.txt").write_text(environment_text(device))
        summary = {
            "experiment": config["experiment"],
            "protocol": config["protocol"],
            "repeat": repeat_index,
            "fold": fold,
            "train_seed": train_seed,
            "split_seed": split_seed,
            "best_epoch": best_epoch,
            "best_validation_accuracy": best_accuracy,
            "test_loss": test["loss"],
            "test_accuracy": test["accuracy"],
            "test_macro_f1": test["macro_f1"],
            "epochs_completed": len(history),
            "runtime_seconds": previous_elapsed + time.monotonic() - started,
            "split_audit": split.audit,
        }
        (output_dir / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
        mlflow.log_metrics(
            {
                "best_validation_accuracy": best_accuracy,
                "test_accuracy": test["accuracy"],
                "test_macro_f1": test["macro_f1"],
                "best_epoch": best_epoch,
                "runtime_seconds": summary["runtime_seconds"],
            }
        )
        for name in ("best.pt", "predictions.csv", "history.csv", "environment.txt", "run.json"):
            mlflow.log_artifact(str(output_dir / name))
    return output_dir
