"""Run the validation-based CNN10 reproduction on UrbanSound8K."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import yaml

from src.data.datasets import make_mel_loader
from src.data.splits import (
    FoldSplit,
    load_metadata,
    make_fold_split,
    recording_class_membership,
    recording_class_pairs,
)
from src.io_utils import json_fingerprint, write_json
from src.pinned_original import ensure_original_on_path
from src.results import (
    MANIFEST_NAME,
    corrected_identity,
    guard_matching_summary,
    output_lock,
    seal_result,
    valid_corrected,
)
from src.training.checkpoint import compatible_lookahead
from src.training.fit import train_model
from src.training.reproducibility import seed_everything

ensure_original_on_path()
from models.panns import Cnn10, Mixup
from optimizer.ralamb import Ralamb

ROOT = Path(__file__).resolve().parents[2]


def corrected_output_dir(config: dict[str, Any], repeat_index: int, fold: int) -> Path:
    return ROOT / config["output_dir"] / f"repeat_{repeat_index:02d}" / f"fold_{fold:02d}"


def save_predictions(
    destination: Path,
    metadata: Any,
    result: dict[str, Any],
    split: FoldSplit,
    config: dict[str, Any],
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
    for name, part in (("train", split.train), ("validation", split.validation), ("development", split.development)):
        groups = set(metadata.iloc[part]["fsID"])
        rows[f"fsid_in_{name}"] = rows["fsID"].isin(groups)
        rows[f"fsid_class_in_{name}"] = recording_class_membership(
            rows, recording_class_pairs(metadata, part)
        )
    for class_id in range(10):
        rows[f"probability_{class_id}"] = result["probabilities"][:, class_id]
    temporary = destination.with_name(destination.name + ".tmp")
    rows.to_csv(temporary, index=False)
    os.replace(temporary, destination)


def _run(_config_path: Path, config: dict[str, Any], repeat_index: int, fold: int) -> Path:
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
    identity = corrected_identity(
        config, repeat_index, fold, len(split.test), str(metadata.attrs["metadata_sha256"])
    )
    output_dir = corrected_output_dir(config, repeat_index, fold)
    output_dir.mkdir(parents=True, exist_ok=True)
    guard_matching_summary(output_dir, "identity", identity)
    if valid_corrected(output_dir, identity):
        print(f"Skipping verified result: {output_dir}", flush=True)
        return output_dir
    _ = (output_dir / MANIFEST_NAME).unlink(missing_ok=True)
    split.to_frame(metadata).to_csv(output_dir / "split.csv", index=False)
    write_json(output_dir / "split_audit.json", split.audit)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Cnn10(classes_num=10).to(device)
    mixup = Mixup(config["training"]["mixup_alpha"], random_seed=train_seed)
    base_optimizer = Ralamb(model.parameters(), lr=config["training"]["learning_rate"])
    optimizer = compatible_lookahead(
        base_optimizer,
        alpha=config["training"]["lookahead_alpha"],
        k=config["training"]["lookahead_k"],
    )
    training = config["training"]
    batch_size = training["batch_size"]
    num_workers = training["num_workers"]
    train_loader = make_mel_loader(
        metadata, split.train, data_dir, "urban", batch_size, True, num_workers, train_seed
    )
    validation_loader = make_mel_loader(
        metadata, split.validation, data_dir, "urban", batch_size, False, num_workers, validation_seed
    )
    test_loader = make_mel_loader(
        metadata, split.test, data_dir, "urban", batch_size, False, num_workers, validation_seed + fold
    )

    run_name = f"{config['experiment']}-r{repeat_index}-f{fold}-s{train_seed}"
    _ = train_model(
        output_dir,
        model,
        mixup,
        optimizer,
        train_loader,
        validation_loader,
        test_loader,
        10,
        config,
        run_name,
        config["mlflow"]["experiment_name"],
        identity,
        summary_extra={"split_audit": split.audit},
        mlflow_extra_params={
            "validation_seed": validation_seed,
            "device": str(device),
            **{f"audit.{key}": value for key, value in split.audit.items()},
        },
        save_predictions_fn=lambda test: save_predictions(
            output_dir / "predictions.csv",
            metadata,
            test,
            split,
            config,
            repeat_index,
            fold,
            train_seed,
            split_seed,
        ),
        artifact_names=("split.csv", "split_audit.json", "predictions.csv"),
        project_root=ROOT,
    )
    _ = seal_result(output_dir, identity, json_fingerprint(config), ROOT)
    return output_dir


def run(config_path: str | Path, repeat_index: int, fold: int) -> Path:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text())
    if not 0 <= repeat_index < len(config["repeats"]):
        raise ValueError(f"Invalid repeat index: {repeat_index}")
    if fold not in config["folds"]:
        raise ValueError(f"Fold {fold} is not configured")
    output_dir = corrected_output_dir(config, repeat_index, fold)
    with output_lock(output_dir):
        return _run(config_path, config, repeat_index, fold)
