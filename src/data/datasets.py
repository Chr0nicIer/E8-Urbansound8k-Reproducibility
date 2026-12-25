"""Read the prepared mel features used by Stage 1 and transfer."""

import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from typing_extensions import override

DatasetName = Literal["urban", "esc50"]


def seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class MelDataset(Dataset[tuple[torch.Tensor, int, int]]):
    def __init__(
        self,
        metadata: pd.DataFrame,
        indices: np.ndarray[Any, Any],
        data_dir: str | Path,
        source: DatasetName,
    ):
        if source not in {"urban", "esc50"}:
            raise ValueError(f"Unknown mel dataset: {source}")
        self.metadata = metadata
        self.indices = np.asarray(indices)
        self.mel_dir = Path(data_dir) / "melTALNet"
        self.source = source

    def __len__(self) -> int:
        return len(self.indices)

    def feature_path(self, row: pd.Series) -> Path:
        if self.source == "urban":
            stem = Path(str(row["slice_file_name"])).stem
            return self.mel_dir / f"fold{int(row['fold'])}" / f"{stem}.npy"
        return self.mel_dir / f"{Path(str(row['filename'])).stem}.npy"

    @override
    def __getitem__(self, item: int) -> tuple[torch.Tensor, int, int]:
        source_index = int(self.indices[item])
        row = self.metadata.iloc[source_index]
        label = int(row["classID"] if self.source == "urban" else row["target"])
        mel = np.load(self.feature_path(row), allow_pickle=False).transpose().copy()
        return torch.from_numpy(mel).float(), label, source_index


def make_mel_loader(
    metadata: pd.DataFrame,
    indices: np.ndarray[Any, Any],
    data_dir: str | Path,
    source: DatasetName,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    *,
    worker_timeout: int = 0,
) -> DataLoader[Any]:
    return DataLoader(
        MelDataset(metadata, indices, data_dir, source),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=num_workers > 0,
        timeout=worker_timeout if num_workers > 0 else 0,
    )
