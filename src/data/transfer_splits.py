"""ESC-50 metadata and source/target transfer splits with overlap controls."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.splits import class_counts, group_train_validation


def load_esc50_metadata(data_dir: str | Path) -> pd.DataFrame:
    data_dir = Path(data_dir)
    path = data_dir / "meta/esc50.csv"
    metadata = pd.read_csv(path)
    required = {"filename", "fold", "target", "category", "src_file"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Missing ESC-50 columns: {sorted(missing)}")
    if len(metadata) != 2000 or bool(metadata["filename"].duplicated().any()):
        raise ValueError("Expected exactly 2000 unique ESC-50 filenames")
    if set(metadata["fold"]) != set(range(1, 6)) or set(metadata["target"]) != set(range(50)):
        raise ValueError("Unexpected ESC-50 folds or targets")
    if bool(metadata[list(required)].isna().to_numpy().any()):
        raise ValueError("ESC-50 metadata contains missing values")
    metadata = metadata.reset_index(drop=True)
    metadata["src_file"] = metadata["src_file"].astype(int)
    metadata.attrs["metadata_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return metadata


def shared_source_recordings(urban: pd.DataFrame, esc50: pd.DataFrame) -> set[int]:
    return set(urban["fsID"].astype(int)).intersection(esc50["src_file"].astype(int))


def _random_control_subset(
    metadata: pd.DataFrame,
    full_indices: np.ndarray[Any, Any],
    clean_indices: np.ndarray[Any, Any],
    overlap: np.ndarray[Any, Any],
    seed: int,
) -> np.ndarray[Any, Any]:
    """Remove nonoverlapping clips with the clean subset's size and class targets."""
    rng = np.random.default_rng(seed)
    remove = []
    clean_removed = np.setdiff1d(full_indices, clean_indices)
    removed_classes = metadata.iloc[clean_removed]["classID"].to_numpy()
    eligible = full_indices[~overlap[full_indices]]
    eligible_classes = metadata.iloc[eligible]["classID"].to_numpy()
    shortage = 0
    for class_id in range(10):
        count = int((removed_classes == class_id).sum())
        candidates = eligible[eligible_classes == class_id]
        selected_count = min(count, len(candidates))
        shortage += count - selected_count
        remove.extend(rng.choice(candidates, size=selected_count, replace=False).tolist())
    if shortage:
        remaining = np.setdiff1d(eligible, np.asarray(remove, dtype=int))
        if len(remaining) < shortage:
            raise ValueError("Not enough non-overlapping clips for random-control")
        remove.extend(rng.choice(remaining, size=shortage, replace=False).tolist())
    return np.setdiff1d(full_indices, np.asarray(remove, dtype=int))


def make_source_split(
    metadata: pd.DataFrame,
    variant: str,
    overlap_fsids: set[int],
    validation_fraction: float,
    validation_seed: int,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], dict[str, Any]]:
    if variant not in {"full", "clean", "random-control"}:
        raise ValueError(f"Unknown source variant: {variant}")
    indices = np.arange(len(metadata))
    train, validation = group_train_validation(
        metadata, indices, "fsID", validation_fraction, validation_seed
    )
    overlap = metadata["fsID"].astype(int).isin(list(overlap_fsids)).to_numpy()
    clean_train = train[~overlap[train]]
    clean_validation = validation[~overlap[validation]]
    if variant == "full":
        selected_train, selected_validation = train, validation
    elif variant == "clean":
        selected_train, selected_validation = clean_train, clean_validation
    else:
        selected_train = _random_control_subset(metadata, train, clean_train, overlap, validation_seed)
        selected_validation = _random_control_subset(
            metadata, validation, clean_validation, overlap, validation_seed + 1
        )
    for selected_indices, clean_indices in (
        (selected_train, clean_train),
        (selected_validation, clean_validation),
    ):
        if variant == "random-control" and len(selected_indices) != len(clean_indices):
            raise AssertionError("random-control and clean sizes differ")
    if set(metadata.iloc[selected_train]["fsID"]).intersection(metadata.iloc[selected_validation]["fsID"]):
        raise ValueError("Source train and validation share fsID")
    if variant == "clean" and metadata.iloc[np.concatenate((selected_train, selected_validation))]["fsID"].isin(list(overlap_fsids)).any():
        raise ValueError("Clean source contains ESC-50 overlaps")
    manifest = {
        "variant": variant,
        "validation_seed": validation_seed,
        "shared_fsid_count": len(overlap_fsids),
        "train_size": len(selected_train),
        "validation_size": len(selected_validation),
        "clean_train_size": len(clean_train),
        "clean_validation_size": len(clean_validation),
        "train_class_counts": class_counts(metadata, selected_train, "classID", 10),
        "validation_class_counts": class_counts(metadata, selected_validation, "classID", 10),
        "train_files": metadata.iloc[selected_train]["slice_file_name"].tolist(),
        "validation_files": metadata.iloc[selected_validation]["slice_file_name"].tolist(),
    }
    return selected_train, selected_validation, manifest


def make_target_split(
    metadata: pd.DataFrame,
    fold: int,
    overlap_fsids: set[int],
    validation_fraction: float,
    validation_seed: int,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], dict[str, Any]]:
    test = np.flatnonzero(metadata["fold"].to_numpy() == fold)
    outer_train = np.setdiff1d(np.arange(len(metadata)), test)
    train, validation = group_train_validation(
        metadata, outer_train, "src_file", validation_fraction, validation_seed
    )
    train_sources = set(metadata.iloc[train]["src_file"])
    validation_sources = set(metadata.iloc[validation]["src_file"])
    test_sources = set(metadata.iloc[test]["src_file"])
    outer_sources = set(metadata.iloc[outer_train]["src_file"])
    test_frame = metadata.iloc[test]
    manifest = {
        "fold": fold,
        "validation_seed": validation_seed,
        "train_size": len(train),
        "validation_size": len(validation),
        "test_size": len(test),
        "outer_train_test_shared_source_count": len(outer_sources.intersection(test_sources)),
        "official_cross_fold_shared_sources": sorted(outer_sources.intersection(test_sources)),
        "train_test_shared_source_count": len(train_sources.intersection(test_sources)),
        "validation_test_shared_source_count": len(validation_sources.intersection(test_sources)),
        "test_clips_with_source_in_train": int(test_frame["src_file"].isin(train_sources).sum()),
        "test_clips_with_source_in_validation": int(test_frame["src_file"].isin(validation_sources).sum()),
        "test_clips_with_source_in_development": int(test_frame["src_file"].isin(outer_sources).sum()),
        "test_overlap_clips": int(test_frame["src_file"].isin(list(overlap_fsids)).sum()),
        "test_overlap_sources": len(test_sources.intersection(overlap_fsids)),
        "metadata_sha256": metadata.attrs.get("metadata_sha256"),
    }
    return train, validation, test, manifest
