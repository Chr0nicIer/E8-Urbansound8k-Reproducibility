import hashlib
from dataclasses import dataclass
from pathlib import Path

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
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    audit: dict

    @property
    def development(self) -> np.ndarray:
        return np.concatenate((self.train, self.validation))

    def to_frame(self, metadata: pd.DataFrame) -> pd.DataFrame:
        frames = []
        for name, indices in (
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
        ):
            frame = metadata.iloc[indices].copy()
            frame.insert(0, "source_index", indices)
            frame["split"] = name
            frames.append(frame)
        return pd.concat(frames).sort_values(["split", "source_index"])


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
    if metadata[["slice_file_name", "fsID", "fold", "classID"]].isna().any().any():
        raise ValueError("Split columns contain missing values")
    filename_groups = metadata["slice_file_name"].str.split("-").str[0]
    if not np.array_equal(filename_groups.to_numpy(), metadata["fsID"].astype(str).to_numpy()):
        raise ValueError("fsID does not match the recording identifier in slice_file_name")
    if not set(metadata["fold"].unique()).issubset(set(range(1, 11))):
        raise ValueError("Official folds must be numbered from 1 to 10")
    metadata = metadata.reset_index(drop=True)
    metadata.attrs["metadata_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return metadata


def _random_fold(metadata: pd.DataFrame, fold: int, split_seed: int) -> np.ndarray:
    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=split_seed)
    labels = metadata["classID"].to_numpy()
    for current_fold, (_, test) in enumerate(splitter.split(metadata, labels), start=1):
        if current_fold == fold:
            return test
    raise ValueError(f"Unknown fold: {fold}")


def _overlapping_groups(metadata: pd.DataFrame, left: np.ndarray, right: np.ndarray) -> set:
    left_groups = set(metadata.iloc[left]["fsID"])
    right_groups = set(metadata.iloc[right]["fsID"])
    return left_groups.intersection(right_groups)


def _recording_class_pairs(metadata: pd.DataFrame, indices: np.ndarray) -> set:
    frame = metadata.iloc[indices]
    return set(zip(frame["fsID"].tolist(), frame["classID"].tolist()))


def _overlapping_recording_class_pairs(
    metadata: pd.DataFrame, left: np.ndarray, right: np.ndarray
) -> set:
    return _recording_class_pairs(metadata, left).intersection(
        _recording_class_pairs(metadata, right)
    )


def _recording_class_membership(frame: pd.DataFrame, pairs: set) -> np.ndarray:
    frame_pairs = zip(frame["fsID"].tolist(), frame["classID"].tolist())
    return np.fromiter((pair in pairs for pair in frame_pairs), dtype=bool, count=len(frame))


def _assert_disjoint_indices(split: FoldSplit) -> None:
    train = set(split.train.tolist())
    validation = set(split.validation.tolist())
    test = set(split.test.tolist())
    if train.intersection(validation) or train.intersection(test) or validation.intersection(test):
        raise ValueError("Train, validation and test indices must be disjoint")


def _class_counts(metadata: pd.DataFrame, indices: np.ndarray) -> dict:
    counts = metadata.iloc[indices]["classID"].value_counts()
    return {str(class_id): int(counts.get(class_id, 0)) for class_id in range(10)}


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

    group_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=validation_seed,
    )
    train_positions, validation_positions = next(
        group_splitter.split(
            outer_train,
            groups=metadata.iloc[outer_train]["fsID"].to_numpy(),
        )
    )
    train = outer_train[train_positions]
    validation = outer_train[validation_positions]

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
    train_pairs = _recording_class_pairs(metadata, train)
    validation_pairs = _recording_class_pairs(metadata, validation)
    development_pairs = _recording_class_pairs(metadata, split.development)
    in_train = test_frame["fsID"].isin(train_groups).to_numpy()
    in_validation = test_frame["fsID"].isin(validation_groups).to_numpy()
    in_development = test_frame["fsID"].isin(development_groups).to_numpy()
    pair_in_train = _recording_class_membership(test_frame, train_pairs)
    pair_in_validation = _recording_class_membership(test_frame, validation_pairs)
    pair_in_development = _recording_class_membership(test_frame, development_pairs)
    audit = {
        "protocol": protocol,
        "fold": fold,
        "split_seed": split_seed,
        "validation_seed": validation_seed,
        "metadata_sha256": metadata.attrs.get("metadata_sha256"),
        "train_size": int(len(train)),
        "validation_size": int(len(validation)),
        "test_size": int(len(test)),
        "outer_train_test_shared_fsid_count": int(len(outer_train_test_groups)),
        "outer_train_test_shared_fsid_class_count": int(len(outer_train_test_pairs)),
        "official_cross_class_shared_fsids": (
            sorted(outer_train_test_groups) if protocol == "official" else []
        ),
        "train_test_shared_fsid_count": int(len(train_test_groups)),
        "train_test_shared_fsid_class_count": int(len(train_test_pairs)),
        "validation_test_shared_fsid_count": int(len(validation_test_groups)),
        "validation_test_shared_fsid_class_count": int(len(validation_test_pairs)),
        "development_test_shared_fsid_count": int(len(development_test_groups)),
        "development_test_shared_fsid_class_count": int(len(development_test_pairs)),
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
        "train_fsid_count": int(len(train_groups)),
        "validation_fsid_count": int(len(validation_groups)),
        "test_fsid_count": int(len(test_frame["fsID"].unique())),
        "test_fsid_class_count": int(len(_recording_class_pairs(metadata, test))),
        "train_class_counts": _class_counts(metadata, train),
        "validation_class_counts": _class_counts(metadata, validation),
        "test_class_counts": _class_counts(metadata, test),
    }
    return FoldSplit(train=train, validation=validation, test=test, audit=audit)
