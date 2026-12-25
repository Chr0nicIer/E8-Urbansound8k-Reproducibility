"""Configure source pretraining and ESC-50 fine-tuning."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.datasets import make_mel_loader
from src.data.splits import load_metadata, split_rows_frame
from src.data.transfer_splits import (
    load_esc50_metadata,
    make_source_split,
    make_target_split,
    shared_source_recordings,
)
from src.io_utils import json_fingerprint, sha256, write_json
from src.pinned_original import ensure_original_on_path
from src.results import (
    MANIFEST_NAME,
    guard_matching_summary,
    output_lock,
    seal_result,
    transfer_identity,
    transfer_provenance,
    valid_source,
    valid_target,
)
from src.training.checkpoint import compatible_lookahead
from src.training.fit import train_model
from src.training.reproducibility import seed_everything

ensure_original_on_path()
from models.panns import Cnn10, Mixup
from optimizer.ralamb import Ralamb

ROOT = Path(__file__).resolve().parents[2]


def source_output_dir(config: dict[str, Any], variant: str, seed: int) -> Path:
    return ROOT / config["source_output_dir"] / variant / f"seed_{seed}"


def target_output_dir(config: dict[str, Any], variant: str, repeat_index: int, fold: int) -> Path:
    return ROOT / config["target_output_dir"] / variant / f"repeat_{repeat_index:02d}" / f"fold_{fold:02d}"


def _make_optimizer_and_mixup(model: torch.nn.Module, training: dict[str, Any], seed: int) -> tuple[Any, Any]:
    mixup = Mixup(training["mixup_alpha"], random_seed=seed)
    optimizer = compatible_lookahead(
        Ralamb(model.parameters(), lr=training["learning_rate"]),
        alpha=training["lookahead_alpha"],
        k=training["lookahead_k"],
    )
    return mixup, optimizer


def _run_source(
    config: dict[str, Any],
    variant: str,
    repeat_index: int,
    output_dir: Path,
) -> Path:
    repeat = config["repeats"][repeat_index]
    seed = repeat["train_seed"]
    urban_dir = ROOT / config["urban_data_dir"]
    urban = load_metadata(urban_dir)
    esc50 = load_esc50_metadata(ROOT / config["esc50_data_dir"])
    overlap = shared_source_recordings(urban, esc50)
    validation_seed = seed + config["source_validation"]["seed_offset"]
    train, validation, manifest = make_source_split(
        urban, variant, overlap, config["source_validation"]["fraction"], validation_seed
    )
    manifest.update(
        {
            "train_seed": seed,
            "urban_metadata_sha256": urban.attrs.get("metadata_sha256"),
            "esc50_metadata_sha256": esc50.attrs.get("metadata_sha256"),
            "shared_fsids": sorted(overlap),
        }
    )
    provenance = transfer_provenance({
        "stage": "source",
        "variant": variant,
        "repeat": repeat_index,
        "train_seed": seed,
        "urban_metadata_sha256": manifest["urban_metadata_sha256"],
        "esc50_metadata_sha256": manifest["esc50_metadata_sha256"],
        "training_sha256": json_fingerprint(config["training"]),
        "validation_sha256": json_fingerprint(config["source_validation"]),
    })
    job_identity = transfer_identity(config, "source", variant, repeat_index, 0, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    guard_matching_summary(output_dir, "identity_sha256", provenance["identity_sha256"])
    if valid_source(output_dir, provenance):
        print(f"Skipping verified result: {output_dir}", flush=True)
        return output_dir
    _ = (output_dir / MANIFEST_NAME).unlink(missing_ok=True)
    seed_everything(seed)
    write_json(output_dir / "source_manifest.json", manifest)
    split_frame = split_rows_frame(urban, (("train", train), ("validation", validation)))
    split_frame.to_csv(output_dir / "split.csv", index=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Cnn10(classes_num=10).to(device)
    mixup, optimizer = _make_optimizer_and_mixup(model, config["training"], seed)
    training = config["training"]
    train_loader = make_mel_loader(
        urban, train, urban_dir, "urban", training["batch_size"], True, training["num_workers"], seed,
        worker_timeout=120,
    )
    validation_loader = make_mel_loader(
        urban, validation, urban_dir, "urban", training["batch_size"], False, training["num_workers"], validation_seed,
        worker_timeout=120,
    )
    _ = train_model(
        output_dir,
        model,
        mixup,
        optimizer,
        train_loader,
        validation_loader,
        None,
        10,
        config,
        f"transfer-source-{variant}-s{seed}",
        config["mlflow"]["source_experiment_name"],
        provenance,
        identity=job_identity,
        artifact_names=("split.csv", "source_manifest.json"),
        project_root=ROOT,
    )
    _ = seal_result(output_dir, job_identity, json_fingerprint(config), ROOT)
    return output_dir


def run_source(config_path: str | Path, variant: str, repeat_index: int) -> Path:
    config = yaml.safe_load(Path(config_path).read_text())
    if variant not in config["variants"]:
        raise ValueError(f"Variant {variant} is not configured")
    if not 0 <= repeat_index < len(config["repeats"]):
        raise ValueError(f"Invalid repeat index: {repeat_index}")
    seed = config["repeats"][repeat_index]["train_seed"]
    output_dir = source_output_dir(config, variant, seed)
    with output_lock(output_dir):
        return _run_source(config, variant, repeat_index, output_dir)


def _save_target_predictions(
    output_dir: Path,
    metadata: pd.DataFrame,
    test: dict[str, Any],
    variant: str,
    repeat_index: int,
    seed: int,
    overlap: set[int],
    train: np.ndarray[Any, Any],
    validation: np.ndarray[Any, Any],
) -> None:
    indices = test["source_indices"]
    predictions = metadata.iloc[indices][["filename", "fold", "target", "category", "src_file"]].copy()
    predictions.insert(0, "source_index", indices)
    predictions["variant"] = variant
    predictions["repeat"] = repeat_index
    predictions["train_seed"] = seed
    predictions["y_true"] = test["targets"]
    predictions["y_pred"] = test["predictions"]
    predictions["correct"] = predictions["y_true"] == predictions["y_pred"]
    predictions["urban_overlap"] = predictions["src_file"].isin(overlap)
    train_sources = set(metadata.iloc[train]["src_file"])
    validation_sources = set(metadata.iloc[validation]["src_file"])
    development_sources = train_sources.union(validation_sources)
    predictions["src_in_train"] = predictions["src_file"].isin(train_sources)
    predictions["src_in_validation"] = predictions["src_file"].isin(validation_sources)
    predictions["src_in_development"] = predictions["src_file"].isin(development_sources)
    for class_id in range(50):
        predictions[f"probability_{class_id}"] = test["probabilities"][:, class_id]
    temporary = output_dir / "predictions.csv.tmp"
    predictions.to_csv(temporary, index=False)
    os.replace(temporary, output_dir / "predictions.csv")


def _run_target(
    config: dict[str, Any],
    variant: str,
    repeat_index: int,
    fold: int,
    source_checkpoint: str | Path,
    output_dir: Path,
) -> Path:
    repeat = config["repeats"][repeat_index]
    seed = repeat["train_seed"]
    source_checkpoint = Path(source_checkpoint).resolve()
    if not source_checkpoint.is_file():
        raise ValueError(f"Missing source checkpoint: {source_checkpoint}")
    source_manifest_path = source_checkpoint.parent / "source_manifest.json"
    if not source_manifest_path.is_file():
        raise ValueError(f"Missing source manifest: {source_manifest_path}")
    esc50_dir = ROOT / config["esc50_data_dir"]
    esc50 = load_esc50_metadata(esc50_dir)
    source_manifest = json.loads(source_manifest_path.read_text())
    if source_manifest["variant"] != variant or source_manifest["train_seed"] != seed:
        raise ValueError("Source checkpoint identity mismatch")
    if source_manifest["esc50_metadata_sha256"] != esc50.attrs["metadata_sha256"]:
        raise ValueError("ESC-50 metadata differs from Stage 2")
    provenance = transfer_provenance({
        "stage": "target",
        "variant": variant,
        "repeat": repeat_index,
        "fold": fold,
        "train_seed": seed,
        "source_checkpoint_sha256": sha256(source_checkpoint),
        "esc50_metadata_sha256": esc50.attrs.get("metadata_sha256"),
        "training_sha256": json_fingerprint(config["training"]),
        "validation_sha256": json_fingerprint(config["target_validation"]),
    })
    job_identity = transfer_identity(config, "target", variant, repeat_index, fold, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    guard_matching_summary(output_dir, "identity_sha256", provenance["identity_sha256"])
    if valid_target(output_dir, provenance):
        print(f"Skipping verified result: {output_dir}", flush=True)
        return output_dir
    _ = (output_dir / MANIFEST_NAME).unlink(missing_ok=True)
    seed_everything(seed)
    overlap = set(source_manifest["shared_fsids"])
    validation_seed = seed + config["target_validation"]["seed_offset"]
    train, validation, test_indices, split_audit = make_target_split(
        esc50,
        fold,
        overlap,
        config["target_validation"]["fraction_of_outer_train"],
        validation_seed,
    )
    write_json(output_dir / "split_audit.json", split_audit)
    split_frame = split_rows_frame(
        esc50, (("train", train), ("validation", validation), ("test", test_indices))
    )
    split_frame.to_csv(output_dir / "split.csv", index=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_state = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
    model = Cnn10(classes_num=50)
    backbone = {
        key: value for key, value in source_state["model_state"].items() if not key.startswith("fc_audioset.")
    }
    missing, unexpected = model.load_state_dict(backbone, strict=False)
    if set(missing) != {"fc_audioset.weight", "fc_audioset.bias"} or unexpected:
        raise ValueError("Source checkpoint has an incompatible CNN10 backbone")
    model = model.to(device)
    mixup, optimizer = _make_optimizer_and_mixup(model, config["training"], seed)
    training = config["training"]
    train_loader = make_mel_loader(
        esc50, train, esc50_dir, "esc50", training["batch_size"], True, training["num_workers"], seed,
        worker_timeout=120,
    )
    validation_loader = make_mel_loader(
        esc50, validation, esc50_dir, "esc50", training["batch_size"], False, training["num_workers"], validation_seed,
        worker_timeout=120,
    )
    test_loader = make_mel_loader(
        esc50, test_indices, esc50_dir, "esc50", training["batch_size"], False, training["num_workers"], validation_seed + fold,
        worker_timeout=120,
    )
    _ = train_model(
        output_dir,
        model,
        mixup,
        optimizer,
        train_loader,
        validation_loader,
        test_loader,
        50,
        config,
        f"transfer-target-{variant}-r{repeat_index}-f{fold}-s{seed}",
        config["mlflow"]["target_experiment_name"],
        provenance,
        identity=job_identity,
        save_predictions_fn=lambda test: _save_target_predictions(
            output_dir, esc50, test, variant, repeat_index, seed, overlap, train, validation
        ),
        artifact_names=("split.csv", "split_audit.json", "predictions.csv"),
        project_root=ROOT,
    )
    _ = seal_result(output_dir, job_identity, json_fingerprint(config), ROOT)
    return output_dir


def run_target(
    config_path: str | Path,
    variant: str,
    repeat_index: int,
    fold: int,
    source_checkpoint: str | Path,
) -> Path:
    config = yaml.safe_load(Path(config_path).read_text())
    if variant not in config["variants"]:
        raise ValueError(f"Variant {variant} is not configured")
    if not 0 <= repeat_index < len(config["repeats"]):
        raise ValueError(f"Invalid repeat index: {repeat_index}")
    if fold not in config["folds"]:
        raise ValueError(f"Fold {fold} is not configured")
    output_dir = target_output_dir(config, variant, repeat_index, fold)
    with output_lock(output_dir):
        return _run_target(config, variant, repeat_index, fold, source_checkpoint, output_dir)
