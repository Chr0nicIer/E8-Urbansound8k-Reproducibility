"""Train transfer models and evaluate prepared batches."""

import os
import sys
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.nn.functional import one_hot

from src.training.checkpoint import (
    atomic_torch_save,
    capture_optimizer_state,
    random_states,
    restore_optimizer_state,
    restore_random_states,
)
from src.training.reproducibility import environment_text

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "original"

sys.path.insert(0, str(ORIGINAL))
from models.panns import do_mixup


def evaluate_batches(model, loader, device, loss_function, classes):
    model.eval()
    losses, probabilities, targets, source_indices = [], [], [], []
    with torch.no_grad():
        for features, labels, indices in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            target = one_hot(labels, num_classes=classes).float()
            output = model(features)
            losses.append(loss_function(output, target).sum().item())
            probabilities.append(output.cpu().numpy())
            targets.append(labels.cpu().numpy())
            source_indices.append(indices.numpy())
    probabilities = np.concatenate(probabilities)
    targets = np.concatenate(targets)
    predictions = probabilities.argmax(axis=1)
    return {
        "loss": float(sum(losses) / (len(targets) * classes)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "probabilities": probabilities,
        "targets": targets,
        "predictions": predictions,
        "source_indices": np.concatenate(source_indices),
    }


def train_epoch(model, loader, device, loss_function, optimizer, mixup, classes: int) -> float:
    model.train()
    train_loss = 0.0
    train_items = 0
    for features, labels, _ in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        target = one_hot(labels, num_classes=classes).float()
        if len(labels) % 2 == 0:
            lambdas = torch.tensor(
                mixup.get_lambda(len(labels)), dtype=torch.float32, device=device
            )
            output = model(features, lambdas)
            target = do_mixup(target, lambdas)
        else:
            output = model(features)
        loss = loss_function(output, target).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(labels)
        train_items += len(labels)
    if not train_items:
        raise ValueError("Training split is empty")
    return train_loss / train_items


def _restore_training(path, model, optimizer, mixup, train_loader):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    restore_optimizer_state(optimizer, checkpoint, path)
    mixup.random_state.set_state(checkpoint["mixup_state"])
    train_loader.generator.set_state(checkpoint["train_generator_state"])
    restore_random_states(checkpoint["random_states"])
    return checkpoint


def train_model(
    output_dir,
    model,
    mixup,
    optimizer,
    train_loader,
    validation_loader,
    test_loader,
    classes,
    config,
    run_name,
    experiment_name,
    provenance,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    loss_function = torch.nn.BCELoss(reduction="none")
    resume_path = output_dir / "resume.pt"
    best_accuracy = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    start_epoch = 1
    previous_elapsed = 0.0
    best_checkpoint = None
    if resume_path.exists():
        restored = _restore_training(resume_path, model, optimizer, mixup, train_loader)
        if any(restored.get(key) != value for key, value in provenance.items()):
            raise ValueError(f"Resume checkpoint does not match the training inputs: {resume_path}")
        best_accuracy = restored["best_accuracy"]
        best_epoch = restored["best_epoch"]
        epochs_without_improvement = restored["epochs_without_improvement"]
        history = restored["history"]
        start_epoch = restored["epoch"] + 1
        previous_elapsed = restored["elapsed_seconds"]
        best_checkpoint = restored.get("best_checkpoint")
        if best_checkpoint is None:
            best_checkpoint = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=False)
            if best_checkpoint["epoch"] != best_epoch:
                raise ValueError(f"Legacy best and resume checkpoints disagree in {output_dir}")
        print(f"Resuming {run_name} after epoch {restored['epoch']}", flush=True)
    mlflow.set_tracking_uri((ROOT / config["mlflow"]["tracking_uri"]).resolve().as_uri())
    mlflow.set_experiment(experiment_name)
    started = time.monotonic()
    with mlflow.start_run(run_name=run_name, tags={"original_commit": config["original_commit"]}):
        mlflow.log_params({f"training.{key}": value for key, value in config["training"].items()})
        mlflow.log_params({key: value for key, value in provenance.items() if isinstance(value, (str, int, float))})
        last_epoch = config["training"]["max_epochs"]
        if epochs_without_improvement >= config["training"]["patience"]:
            last_epoch = start_epoch - 1
        for epoch in range(start_epoch, last_epoch + 1):
            train_loss = train_epoch(
                model, train_loader, device, loss_function, optimizer, mixup, classes
            )
            validation = evaluate_batches(model, validation_loader, device, loss_function, classes)
            epoch_metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["accuracy"],
                "validation_macro_f1": validation["macro_f1"],
            }
            history.append(epoch_metrics)
            mlflow.log_metrics(
                {key: value for key, value in epoch_metrics.items() if key != "epoch"}, step=epoch
            )
            if validation["accuracy"] > best_accuracy:
                best_accuracy = validation["accuracy"]
                best_epoch = epoch
                epochs_without_improvement = 0
                best_checkpoint = {
                        "model_state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                        "epoch": epoch,
                        "validation_accuracy": best_accuracy,
                        "validation_macro_f1": validation["macro_f1"],
                        **provenance,
                }
            else:
                epochs_without_improvement += 1
            history_frame = pd.DataFrame(history)
            history_frame.to_csv(output_dir / "history.csv.tmp", index=False)
            os.replace(output_dir / "history.csv.tmp", output_dir / "history.csv")
            elapsed = previous_elapsed + time.monotonic() - started
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    **capture_optimizer_state(optimizer),
                    "best_checkpoint": best_checkpoint,
                    "mixup_state": mixup.random_state.get_state(),
                    "train_generator_state": train_loader.generator.get_state(),
                    "random_states": random_states(),
                    "best_accuracy": best_accuracy,
                    "best_epoch": best_epoch,
                    "epochs_without_improvement": epochs_without_improvement,
                    "history": history,
                    "elapsed_seconds": elapsed,
                    **provenance,
                },
                resume_path,
            )
            if epochs_without_improvement >= config["training"]["patience"]:
                break
        if best_checkpoint is None:
            raise RuntimeError(f"No best checkpoint for {run_name}")
        atomic_torch_save(best_checkpoint, output_dir / "best.pt")
        model.load_state_dict(best_checkpoint["model_state"])
        result = {
            "complete": True,
            "best_epoch": best_epoch,
            "best_validation_accuracy": best_accuracy,
            "epochs_completed": len(history),
            "runtime_seconds": previous_elapsed + time.monotonic() - started,
            **provenance,
        }
        if test_loader is not None:
            test = evaluate_batches(model, test_loader, device, loss_function, classes)
            result.update(
                {
                    "test_loss": test["loss"],
                    "test_accuracy": test["accuracy"],
                    "test_macro_f1": test["macro_f1"],
                }
            )
        (output_dir / "environment.txt").write_text(environment_text(device))
        mlflow.log_metrics(
            {
                "best_validation_accuracy": best_accuracy,
                "best_epoch": best_epoch,
                "runtime_seconds": result["runtime_seconds"],
                **({key: result[key] for key in ("test_accuracy", "test_macro_f1")} if test_loader is not None else {}),
            }
        )
        for name in ("best.pt", "history.csv", "environment.txt"):
            mlflow.log_artifact(str(output_dir / name))
        if test_loader is not None:
            return result, test
        return result, None
