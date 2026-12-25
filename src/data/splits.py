"""UrbanSound8K metadata validation and official/random fold splits."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold

REQUIRED_COLUMNS = {
    "slice_file_name",
    "fsID",
    "fold",
    "classID",
    "class",
}
EXPECTED_ROWS = 8732


@dataclass(frozen=True)
class FoldSplit:
    train: np.ndarray[Any, Any]
    validation: np.ndarray[Any, Any]
    test: np.ndarray[Any, Any]
    audit: dict[str, Any]

    @property
    def development(self) -> np.ndarray[Any, Any]:
        return np.concatenate((self.train, self.validation))

    def to_frame(self, metadata: pd.DataFrame) -> pd.DataFrame:
        parts = (("train", self.train), ("validation", self.validation), ("test", self.test))
        return split_rows_frame(metadata, parts, sort=True)


def split_rows_frame(
    metadata: pd.DataFrame,
    parts: Iterable[tuple[str, np.ndarray[Any, Any]]],
    *,
    sort: bool = False,
) -> pd.DataFrame:
    frames = []
    for name, indices in parts:
        frame = metadata.iloc[indices].copy()
        frame.insert(0, "source_index", indices)
        frame["split"] = name
        frames.append(frame)
    combined = pd.concat(frames)
    if sort:
        combined = combined.sort_values(["split", "source_index"])
    return combined


def class_counts(
    metadata: pd.DataFrame,
    indices: np.ndarray[Any, Any],
    label_column: str = "classID",
    classes: int = 10,
) -> dict[str, int]:
    counts = metadata.iloc[indices][label_column].value_counts()
    return {str(label): int(counts.get(label, 0)) for label in range(classes)}


def group_train_validation(
    metadata: pd.DataFrame,
    indices: np.ndarray[Any, Any],
    group_column: str,
    fraction: float,
    seed: int,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    train_positions, validation_positions = next(
        splitter.split(indices, groups=metadata.iloc[indices][group_column].to_numpy())
    )
    train = indices[train_positions]
    validation = indices[validation_positions]
    if set(metadata.iloc[train][group_column]).intersection(metadata.iloc[validation][group_column]):
        raise ValueError("Train and validation groups overlap")
    return train, validation


def recording_class_pairs(metadata: pd.DataFrame, indices: np.ndarray[Any, Any]) -> set[Any]:
    frame = metadata.iloc[indices]
    return set(zip(frame["fsID"].tolist(), frame["classID"].tolist()))


def recording_class_membership(frame: pd.DataFrame, pairs: set[Any]) -> np.ndarray[Any, Any]:
    frame_pairs = zip(frame["fsID"].tolist(), frame["classID"].tolist())
    return np.fromiter((pair in pairs for pair in frame_pairs), dtype=bool, count=len(frame))


def load_metadata(data_dir: str | Path) -> pd.DataFrame:
    path = Path(data_dir) / "metadata" / "UrbanSound8K.csv"
    metadata = pd.read_csv(path)
    missing = REQUIRED_COLUMNS.difference(metadata.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, found {len(metadata)}")
    if metadata["slice_file_name"].duplicated().any():
        raise ValueError("slice_file_name must be unique")
    if bool(metadata[["slice_file_name", "fsID", "fold", "classID"]].isna().to_numpy().any()):
        raise ValueError("Split columns contain missing values")
    filename_groups = metadata["slice_file_name"].str.split("-").str[0]
    if not np.array_equal(filename_groups.to_numpy(), metadata["fsID"].astype(str).to_numpy()):
        raise ValueError("fsID does not match the recording identifier in slice_file_name")
    if not set(metadata["fold"].unique()).issubset(set(range(1, 11))):
        raise ValueError("Official folds must be numbered from 1 to 10")
    metadata = metadata.reset_index(drop=True)
    metadata.attrs["metadata_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return metadata


def _random_fold(metadata: pd.DataFrame, fold: int, split_seed: int) -> np.ndarray[Any, Any]:
    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=split_seed)
    labels = metadata["classID"].to_numpy()
    for current_fold, (_, test) in enumerate(splitter.split(metadata, labels), start=1):
        if current_fold == fold:
            return test
    raise ValueError(f"Unknown fold: {fold}")


def _overlapping_groups(metadata: pd.DataFrame, left: np.ndarray[Any, Any], right: np.ndarray[Any, Any]) -> set[Any]:
    left_groups = set(metadata.iloc[left]["fsID"])
    right_groups = set(metadata.iloc[right]["fsID"])
    return left_groups.intersection(right_groups)


def _overlapping_recording_class_pairs(
    metadata: pd.DataFrame, left: np.ndarray[Any, Any], right: np.ndarray[Any, Any]
) -> set[Any]:
    return recording_class_pairs(metadata, left).intersection(
        recording_class_pairs(metadata, right)
    )


def _assert_disjoint_indices(split: FoldSplit) -> None:
    train = set(split.train.tolist())
    validation = set(split.validation.tolist())
    test = set(split.test.tolist())
    if train.intersection(validation) or train.intersection(test) or validation.intersection(test):
        raise ValueError("Train, validation and test indices must be disjoint")


def make_fold_split(
    metadata: pd.DataFrame,
    protocol: str,
    fold: int,
    split_seed: int,
    validation_fraction: float,
    validation_seed: int,
) -> FoldSplit:
    if protocol == "official":
        test = np.flatnonzero(metadata["fold"].to_numpy() == fold)
    elif protocol == "random":
        test = _random_fold(metadata, fold, split_seed)
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    outer_train = np.setdiff1d(np.arange(len(metadata)), test)
    outer_train_test_groups = _overlapping_groups(metadata, outer_train, test)
    outer_train_test_pairs = _overlapping_recording_class_pairs(metadata, outer_train, test)
    if protocol == "official" and outer_train_test_pairs:
        raise ValueError(
            "Official folds share (fsID, classID) pairs between outer train and test"
        )

    train, validation = group_train_validation(
        metadata, outer_train, "fsID", validation_fraction, validation_seed
    )
    train_test_groups = _overlapping_groups(metadata, train, test)
    validation_test_groups = _overlapping_groups(metadata, validation, test)
    train_validation_groups = _overlapping_groups(metadata, train, validation)
    if train_validation_groups:
        raise ValueError("Validation leakage: train and validation share fsID values")

    split = FoldSplit(train=train, validation=validation, test=test, audit={})
    _assert_disjoint_indices(split)
    development_test_groups = _overlapping_groups(metadata, split.development, test)
    train_test_pairs = _overlapping_recording_class_pairs(metadata, train, test)
    validation_test_pairs = _overlapping_recording_class_pairs(metadata, validation, test)
    development_test_pairs = _overlapping_recording_class_pairs(
        metadata, split.development, test
    )
    test_frame = metadata.iloc[test]
    train_groups = set(metadata.iloc[train]["fsID"])
    validation_groups = set(metadata.iloc[validation]["fsID"])
    development_groups = set(metadata.iloc[split.development]["fsID"])
    pair_in_train = recording_class_membership(test_frame, recording_class_pairs(metadata, train))
    pair_in_validation = recording_class_membership(
        test_frame, recording_class_pairs(metadata, validation)
    )
    pair_in_development = recording_class_membership(
        test_frame, recording_class_pairs(metadata, split.development)
    )
    in_train = test_frame["fsID"].isin(train_groups).to_numpy()
    in_validation = test_frame["fsID"].isin(validation_groups).to_numpy()
    in_development = test_frame["fsID"].isin(development_groups).to_numpy()
    audit = {
        "protocol": protocol,
        "fold": fold,
        "split_seed": split_seed,
        "validation_seed": validation_seed,
        "metadata_sha256": metadata.attrs.get("metadata_sha256"),
        "train_size": len(train),
        "validation_size": len(validation),
        "test_size": len(test),
        "outer_train_test_shared_fsid_count": len(outer_train_test_groups),
        "outer_train_test_shared_fsid_class_count": len(outer_train_test_pairs),
        "official_cross_class_shared_fsids": (
            sorted(outer_train_test_groups) if protocol == "official" else []
        ),
        "train_test_shared_fsid_count": len(train_test_groups),
        "train_test_shared_fsid_class_count": len(train_test_pairs),
        "validation_test_shared_fsid_count": len(validation_test_groups),
        "validation_test_shared_fsid_class_count": len(validation_test_pairs),
        "development_test_shared_fsid_count": len(development_test_groups),
        "development_test_shared_fsid_class_count": len(development_test_pairs),
        "test_clips_with_fsid_in_train": int(in_train.sum()),
        "test_clips_with_fsid_in_validation": int(in_validation.sum()),
        "test_clips_with_fsid_in_development": int(in_development.sum()),
        "test_clips_with_fsid_class_in_train": int(pair_in_train.sum()),
        "test_clips_with_fsid_class_in_validation": int(pair_in_validation.sum()),
        "test_clips_with_fsid_class_in_development": int(pair_in_development.sum()),
        "test_leakage_fraction": float(in_train.mean()),
        "test_validation_leakage_fraction": float(in_validation.mean()),
        "test_development_leakage_fraction": float(in_development.mean()),
        "test_fsid_class_leakage_fraction": float(pair_in_train.mean()),
        "test_fsid_class_validation_leakage_fraction": float(pair_in_validation.mean()),
        "test_fsid_class_development_leakage_fraction": float(pair_in_development.mean()),
        "train_fsid_count": len(train_groups),
        "validation_fsid_count": len(validation_groups),
        "test_fsid_count": len(test_frame["fsID"].unique()),
        "test_fsid_class_count": len(recording_class_pairs(metadata, test)),
        "train_class_counts": class_counts(metadata, train),
        "validation_class_counts": class_counts(metadata, validation),
        "test_class_counts": class_counts(metadata, test),
    }
    return FoldSplit(train=train, validation=validation, test=test, audit=audit)
