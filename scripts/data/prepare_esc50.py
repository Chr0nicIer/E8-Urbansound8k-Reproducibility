import argparse
import json
import os
import platform
import shutil
import sys
import tarfile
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
from src.io_utils import safe_extract, sha256

COMMIT = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
URL = f"https://github.com/karolpiczak/ESC-50/archive/{COMMIT}.tar.gz"


def valid_archive(path: Path) -> bool:
    try:
        with tarfile.open(path, "r:gz") as archive:
            _ = archive.getmembers()
        return True
    except (OSError, tarfile.TarError):
        return False


def download_dataset(data_dir: Path) -> None:
    metadata_path = data_dir / "meta/esc50.csv"
    audio_dir = data_dir / "audio"
    if metadata_path.exists() and len(list(audio_dir.glob("*.wav"))) == 2000:
        print(f"Dataset already exists: {data_dir}")
        return
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = data_dir.parent / f"ESC-50-{COMMIT}.tar.gz"
    if not valid_archive(archive):
        archive.unlink(missing_ok=True)
        partial = archive.with_name(archive.name + ".download")
        partial.unlink(missing_ok=True)
        print(f"Downloading {URL}")
        try:
            _ = urllib.request.urlretrieve(URL, partial)
            if not valid_archive(partial):
                raise RuntimeError("Downloaded ESC-50 archive is incomplete or invalid")
            os.replace(partial, archive)
        finally:
            partial.unlink(missing_ok=True)
    temporary = data_dir.parent / ".esc50-extract"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    try:
        safe_extract(archive, temporary)
        extracted = temporary / f"ESC-50-{COMMIT}"
        if not (extracted / "meta/esc50.csv").exists():
            raise RuntimeError("ESC-50 metadata was not found after extraction")
        _ = shutil.copytree(extracted, data_dir, dirs_exist_ok=True)
    finally:
        shutil.rmtree(temporary)
    _ = (data_dir / "source-archive.sha256").write_text(sha256(archive) + "\n")


def compute_one_mel(row: Any, data_dir: Path, overwrite: bool) -> str:
    destination = data_dir / "melTALNet" / f"{Path(row.filename).stem}.npy"
    ensure_mel(destination, lambda: compute_log_mel(data_dir / "audio" / row.filename), overwrite)
    return str(destination)


def compute_mels(data_dir: Path, num_workers: int, overwrite: bool) -> None:
    metadata = pd.read_csv(data_dir / "meta/esc50.csv")
    if len(metadata) != 2000 or metadata["filename"].nunique() != 2000:
        raise ValueError("Expected exactly 2000 unique ESC-50 clips")
    worker = partial(compute_one_mel, data_dir=data_dir, overwrite=overwrite)
    _ = Parallel(n_jobs=num_workers)(
        delayed(worker)(row) for row in tqdm(list(metadata.itertuples(index=False)), desc="ESC-50 log-mel")
    )
    manifest = {
        "source_url": URL,
        "commit": COMMIT,
        "sample_rate": SAMPLE_RATE,
        "duration": "original full clips; no cropping or padding",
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
    _ = parser.add_argument("--data-dir", default=str(ROOT / "data/ESC-50"))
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
