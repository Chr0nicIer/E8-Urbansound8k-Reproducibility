import argparse
import json
import os
import platform
import sys
import urllib.request
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.mel import MEL_PARAMETERS, SAMPLE_RATE, compute_log_mel, ensure_mel
from src.io_utils import md5sum, safe_extract

URL = "https://zenodo.org/record/1203745/files/UrbanSound8K.tar.gz"
MD5 = "9aa69802bbf37fb986f71ec1483a196e"
PADDED_LENGTH = 178017


def download_dataset(data_dir: Path) -> None:
    metadata_path = data_dir / "metadata" / "UrbanSound8K.csv"
    if metadata_path.exists():
        print(f"Dataset already exists: {data_dir}")
        return
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = data_dir.parent / "UrbanSound8K.tar.gz"
    archive_ok = archive.is_file() and md5sum(archive) == MD5
    if not archive_ok:
        partial = archive.with_name(archive.name + ".part")
        partial.unlink(missing_ok=True)
        print(f"Downloading {URL}")
        try:
            _ = urllib.request.urlretrieve(URL, partial)
            actual_md5 = md5sum(partial)
            if actual_md5 != MD5:
                raise RuntimeError(f"MD5 mismatch: expected {MD5}, found {actual_md5}")
            os.replace(partial, archive)
        finally:
            partial.unlink(missing_ok=True)
    safe_extract(archive, data_dir.parent)
    if not metadata_path.exists():
        raise RuntimeError(f"Metadata was not found after extraction: {metadata_path}")


def compute_one_mel(row: Any, data_dir: Path, overwrite: bool) -> str:
    source = data_dir / "audio" / f"fold{int(row.fold)}" / row.slice_file_name
    destination = (
        data_dir
        / "melTALNet"
        / f"fold{int(row.fold)}"
        / f"{Path(row.slice_file_name).stem}.npy"
    )
    ensure_mel(destination, lambda: compute_log_mel(source, PADDED_LENGTH), overwrite)
    return str(destination)


def compute_mels(data_dir: Path, num_workers: int, overwrite: bool) -> None:
    metadata = pd.read_csv(data_dir / "metadata" / "UrbanSound8K.csv")
    for fold in range(1, 11):
        (data_dir / "melTALNet" / f"fold{fold}").mkdir(parents=True, exist_ok=True)
    rows = list(metadata.itertuples(index=False))
    worker = partial(compute_one_mel, data_dir=data_dir, overwrite=overwrite)
    _ = Parallel(n_jobs=num_workers)(
        delayed(worker)(row) for row in tqdm(rows, desc="Log-mel spectrograms")
    )
    manifest = {
        "source_url": URL,
        "source_md5": MD5,
        "sample_rate": SAMPLE_RATE,
        "padded_length": PADDED_LENGTH,
        "padding": "left zeros",
        "channels": "mono via librosa.load",
        "log_mel": "librosa.power_to_db defaults",
        "mel_parameters": MEL_PARAMETERS,
        "python": platform.python_version(),
        "librosa": version("librosa"),
        "numpy": np.__version__,
        "files": len(metadata),
    }
    _ = (data_dir / "preparation.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    _ = parser.add_argument("--data-dir", default=str(ROOT / "data" / "UrbanSound8K"))
    _ = parser.add_argument("--download", action="store_true")
    _ = parser.add_argument("--mel", action="store_true")
    _ = parser.add_argument("--num-workers", type=int, default=4)
    _ = parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.download and not args.mel:
        parser.error("Select --download and/or --mel")
    if args.num_workers < 1:
        parser.error("--num-workers must be positive")
    data_dir = Path(args.data_dir).resolve()
    if args.download:
        download_dataset(data_dir)
    if args.mel:
        compute_mels(data_dir, args.num_workers, args.overwrite)


if __name__ == "__main__":
    main()
