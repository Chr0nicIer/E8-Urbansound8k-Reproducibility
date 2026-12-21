"""Configure source pretraining and ESC-50 fine-tuning."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.nn.functional import one_hot

from src.data.datasets import MelDataset, make_mel_loader
from src.data.splits import load_metadata
from src.data.transfer_splits import (
    load_esc50_metadata, make_source_split, make_target_split, shared_source_recordings,
)
from src.pipeline.storage import sha256, write_json
from src.training.checkpoint import compatible_lookahead
from src.training.fit import train_model
from src.training.reproducibility import seed_everything

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "original"

sys.path.insert(0, str(ORIGINAL))
from models.panns import Cnn10, Mixup, do_mixup
from optimizer.ralamb import Ralamb


def run_source(config_path: str | Path, variant: str, repeat_index: int) -> Path:
    with open(config_path) as file:
        config = yaml.safe_load(file)
    repeat = config["repeats"][repeat_index]
    seed = repeat["train_seed"]
    output_dir = ROOT / config["source_output_dir"] / variant / f"seed_{seed}"
    try:
        summary = json.loads((output_dir / "run.json").read_text())
        if (
            summary.get("complete")
            and summary.get("stage") == "source"
            and summary.get("variant") == variant
            and summary.get("train_seed") == seed
            and all((output_dir / name).is_file() for name in ("best.pt", "source_manifest.json", "history.csv"))
        ):
            return output_dir
    except (OSError, ValueError):
        pass
    seed_everything(seed)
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
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "source_manifest.json", manifest)
    split_frames = []
    for name, indices in (("train", train), ("validation", validation)):
        frame = urban.iloc[indices].copy()
        frame.insert(0, "source_index", indices)
        frame["split"] = name
        split_frames.append(frame)
    pd.concat(split_frames).to_csv(output_dir / "split.csv", index=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Cnn10(classes_num=10).to(device)
    mixup = Mixup(config["training"]["mixup_alpha"], random_seed=seed)
    optimizer = compatible_lookahead(
        Ralamb(model.parameters(), lr=config["training"]["learning_rate"]),
        alpha=config["training"]["lookahead_alpha"],
        k=config["training"]["lookahead_k"],
    )
    training = config["training"]
    train_loader = make_mel_loader(
        urban, train, urban_dir, "urban", training["batch_size"], True, training["num_workers"], seed,
        worker_timeout=120,
    )
    validation_loader = make_mel_loader(
        urban, validation, urban_dir, "urban", training["batch_size"], False, training["num_workers"], validation_seed,
        worker_timeout=120,
    )
    provenance = {
        "stage": "source",
        "variant": variant,
        "repeat": repeat_index,
        "train_seed": seed,
        "urban_metadata_sha256": manifest["urban_metadata_sha256"],
        "esc50_metadata_sha256": manifest["esc50_metadata_sha256"],
    }
    result, _ = train_model(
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
    )
    write_json(output_dir / "run.json", result)
    return output_dir


def smoke_cuda(stage: str, config_path: str | Path) -> None:
    """Exercise a training batch without writing to any run directory."""
    config = yaml.safe_load(Path(config_path).read_text())
    training = config["training"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the controlled Python environment")
    esc_dir = ROOT / config["esc50_data_dir"]
    esc = load_esc50_metadata(esc_dir)
    if stage == "source":
        data_dir = ROOT / config["urban_data_dir"]
        metadata = load_metadata(data_dir)
        overlap = shared_source_recordings(metadata, esc)
        fraction = config["source_validation"]["fraction"]
        for repeat in config["repeats"]:
            seed = repeat["train_seed"] + config["source_validation"]["seed_offset"]
            for variant in config["variants"]:
                make_source_split(metadata, variant, overlap, fraction, seed)
        classes, kind = 10, "urban"
    else:
        data_dir, metadata = esc_dir, esc
        classes, kind = 50, "esc50"
        if not metadata.groupby("fold").size().eq(400).all():
            raise ValueError("ESC-50 must contain 400 clips per fold")

    seed_everything(42)
    batch_size = training["batch_size"]
    dataset = MelDataset(metadata, np.arange(len(metadata)), data_dir, kind)
    expected_shape = None
    for _, row in metadata.iterrows():
        path = dataset.feature_path(row)
        feature = np.load(path, mmap_mode="r", allow_pickle=False)
        if expected_shape is None:
            expected_shape = feature.shape
        if feature.shape != expected_shape or feature.ndim != 2 or feature.shape[0] != 64 or feature.shape[1] < 24:
            raise ValueError(f"Inconsistent mel dimensions: {path} ({feature.shape})")
        if not np.issubdtype(feature.dtype, np.number) or not np.isfinite(feature).all():
            raise ValueError(f"Invalid mel values: {path}")
    loader = make_mel_loader(
        metadata, np.arange(batch_size), data_dir, kind, batch_size, False, training["num_workers"], 42,
        worker_timeout=120,
    )
    features, labels, _ = next(iter(loader))
    model = Cnn10(classes_num=classes).cuda()
    optimizer = compatible_lookahead(
        Ralamb(model.parameters(), lr=training["learning_rate"]),
        alpha=training["lookahead_alpha"], k=training["lookahead_k"],
    )
    mixup = Mixup(training["mixup_alpha"], random_seed=42)
    lambdas = torch.as_tensor(mixup.get_lambda(batch_size), dtype=torch.float32, device="cuda")
    predictions = model(features.cuda(), lambdas)
    targets = do_mixup(one_hot(labels.cuda(), num_classes=classes).float(), lambdas)
    loss = torch.nn.functional.binary_cross_entropy(predictions, targets)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    print(f"CUDA smoke passed on {torch.cuda.get_device_name()}: {stage}, batch={batch_size}", flush=True)


def run_target(
    config_path: str | Path,
    variant: str,
    repeat_index: int,
    fold: int,
    source_checkpoint: str | Path,
) -> Path:
    with open(config_path) as file:
        config = yaml.safe_load(file)
    repeat = config["repeats"][repeat_index]
    seed = repeat["train_seed"]
    output_dir = ROOT / config["target_output_dir"] / variant / f"repeat_{repeat_index:02d}" / f"fold_{fold:02d}"
    if (output_dir / "run.json").is_file() and (output_dir / "predictions.csv").is_file():
        try:
            summary = json.loads((output_dir / "run.json").read_text())
            saved_predictions = pd.read_csv(output_dir / "predictions.csv")
            if (
                summary.get("complete")
                and summary.get("stage") == "target"
                and summary.get("variant") == variant
                and summary.get("repeat") == repeat_index
                and summary.get("fold") == fold
                and summary.get("train_seed") == seed
                and summary.get("source_checkpoint_sha256") == sha256(Path(source_checkpoint))
                and len(saved_predictions) == 400
                and saved_predictions["source_index"].nunique() == 400
                and {"urban_overlap", "correct", "src_file", "y_true", "y_pred"} <= set(saved_predictions.columns)
            ):
                return output_dir
        except (ValueError, KeyError, OSError):
            pass
    seed_everything(seed)
    esc50_dir = ROOT / config["esc50_data_dir"]
    esc50 = load_esc50_metadata(esc50_dir)
    source_checkpoint = Path(source_checkpoint)
    source_manifest_path = source_checkpoint.parent / "source_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    if source_manifest["variant"] != variant or source_manifest["train_seed"] != seed:
        raise ValueError("Source checkpoint identity mismatch")
    if source_manifest["esc50_metadata_sha256"] != esc50.attrs["metadata_sha256"]:
        raise ValueError("ESC-50 metadata differs from Stage 2")
    overlap = set(source_manifest["shared_fsids"])
    validation_seed = seed + config["target_validation"]["seed_offset"]
    train, validation, test_indices, split_audit = make_target_split(
        esc50,
        fold,
        overlap,
        config["target_validation"]["fraction_of_outer_train"],
        validation_seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "split_audit.json", split_audit)
    split_frames = []
    for name, indices in (("train", train), ("validation", validation), ("test", test_indices)):
        frame = esc50.iloc[indices].copy()
        frame.insert(0, "source_index", indices)
        frame["split"] = name
        split_frames.append(frame)
    pd.concat(split_frames).to_csv(output_dir / "split.csv", index=False)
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
    mixup = Mixup(config["training"]["mixup_alpha"], random_seed=seed)
    optimizer = compatible_lookahead(
        Ralamb(model.parameters(), lr=config["training"]["learning_rate"]),
        alpha=config["training"]["lookahead_alpha"],
        k=config["training"]["lookahead_k"],
    )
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
    provenance = {
        "stage": "target",
        "variant": variant,
        "repeat": repeat_index,
        "fold": fold,
        "train_seed": seed,
        "source_checkpoint_sha256": sha256(source_checkpoint),
        "esc50_metadata_sha256": esc50.attrs.get("metadata_sha256"),
    }
    result, test = train_model(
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
    )
    indices = test["source_indices"]
    predictions = esc50.iloc[indices][["filename", "fold", "target", "category", "src_file"]].copy()
    predictions.insert(0, "source_index", indices)
    predictions["variant"] = variant
    predictions["repeat"] = repeat_index
    predictions["train_seed"] = seed
    predictions["y_true"] = test["targets"]
    predictions["y_pred"] = test["predictions"]
    predictions["correct"] = predictions["y_true"] == predictions["y_pred"]
    predictions["urban_overlap"] = predictions["src_file"].isin(overlap)
    train_sources = set(esc50.iloc[train]["src_file"])
    validation_sources = set(esc50.iloc[validation]["src_file"])
    development_sources = train_sources.union(validation_sources)
    predictions["src_in_train"] = predictions["src_file"].isin(train_sources)
    predictions["src_in_validation"] = predictions["src_file"].isin(validation_sources)
    predictions["src_in_development"] = predictions["src_file"].isin(development_sources)
    for class_id in range(50):
        predictions[f"probability_{class_id}"] = test["probabilities"][:, class_id]
    temporary = output_dir / "predictions.csv.tmp"
    predictions.to_csv(temporary, index=False)
    os.replace(temporary, output_dir / "predictions.csv")
    write_json(output_dir / "run.json", result)
    return output_dir
