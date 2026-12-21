import argparse
import hashlib
import json
import platform
import shutil
import tarfile
import urllib.request
from functools import partial
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
URL = f"https://github.com/karolpiczak/ESC-50/archive/{COMMIT}.tar.gz"
SAMPLE_RATE = 44100
MEL_PARAMETERS = {
    "n_fft": 2822,
    "hop_length": 1103,
    "n_mels": 64,
    "fmin": 0,
    "fmax": 8000,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if target != destination and destination not in target.parents:
                raise RuntimeError(f"Unsafe archive member: {member.name}")
            if member.issym() or member.islnk():
                raise RuntimeError(f"Archive links are not accepted: {member.name}")
        tar.extractall(destination)


def download_dataset(data_dir: Path) -> None:
    metadata_path = data_dir / "meta/esc50.csv"
    audio_dir = data_dir / "audio"
    if metadata_path.exists() and len(list(audio_dir.glob("*.wav"))) == 2000:
        print(f"Dataset already exists: {data_dir}")
        return
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = data_dir.parent / f"ESC-50-{COMMIT}.tar.gz"
    if not archive.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, archive)
    temporary = data_dir.parent / ".esc50-extract"
    if temporary.exists():
        raise RuntimeError(f"Remove stale extraction directory: {temporary}")
    temporary.mkdir()
    safe_extract(archive, temporary)
    extracted = temporary / f"ESC-50-{COMMIT}"
    if not (extracted / "meta/esc50.csv").exists():
        raise RuntimeError("ESC-50 metadata was not found after extraction")
    shutil.copytree(extracted, data_dir, dirs_exist_ok=True)
    shutil.rmtree(temporary)
    (data_dir / "source-archive.sha256").write_text(sha256(archive) + "\n")


def compute_one_mel(row, data_dir: Path, overwrite: bool) -> str:
    destination = data_dir / "melTALNet" / f"{Path(row.filename).stem}.npy"
    if destination.exists() and not overwrite:
        return str(destination)
    wav = librosa.load(data_dir / "audio" / row.filename, sr=SAMPLE_RATE)[0]
    mel = librosa.feature.melspectrogram(y=wav, sr=SAMPLE_RATE, **MEL_PARAMETERS)
    log_mel = librosa.power_to_db(mel)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, log_mel)
    return str(destination)


def compute_mels(data_dir: Path, num_workers: int, overwrite: bool) -> None:
    metadata = pd.read_csv(data_dir / "meta/esc50.csv")
    if len(metadata) != 2000 or metadata["filename"].nunique() != 2000:
        raise ValueError("Expected exactly 2000 unique ESC-50 clips")
    worker = partial(compute_one_mel, data_dir=data_dir, overwrite=overwrite)
    Parallel(n_jobs=num_workers)(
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
        "librosa": librosa.__version__,
        "numpy": np.__version__,
        "files": len(metadata),
    }
    (data_dir / "preparation.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data/ESC-50"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--mel", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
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
