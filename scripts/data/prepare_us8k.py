import argparse
import hashlib
import json
import platform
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
URL = "https://zenodo.org/record/1203745/files/UrbanSound8K.tar.gz"
MD5 = "9aa69802bbf37fb986f71ec1483a196e"
SAMPLE_RATE = 44100
PADDED_LENGTH = 178017
MEL_PARAMETERS = {
    "n_fft": 2822,
    "hop_length": 1103,
    "n_mels": 64,
    "fmin": 0,
    "fmax": 8000,
}


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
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
    metadata_path = data_dir / "metadata" / "UrbanSound8K.csv"
    if metadata_path.exists():
        print(f"Dataset already exists: {data_dir}")
        return
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = data_dir.parent / "UrbanSound8K.tar.gz"
    if not archive.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, archive)
    actual_md5 = md5sum(archive)
    if actual_md5 != MD5:
        raise RuntimeError(f"MD5 mismatch: expected {MD5}, found {actual_md5}")
    safe_extract(archive, data_dir.parent)
    if not metadata_path.exists():
        raise RuntimeError(f"Metadata was not found after extraction: {metadata_path}")


def compute_one_mel(row, data_dir: Path, overwrite: bool) -> str:
    source = data_dir / "audio" / f"fold{int(row.fold)}" / row.slice_file_name
    destination = (
        data_dir
        / "melTALNet"
        / f"fold{int(row.fold)}"
        / f"{Path(row.slice_file_name).stem}.npy"
    )
    if destination.exists() and not overwrite:
        return str(destination)
    wav = librosa.load(source, sr=SAMPLE_RATE)[0]
    if len(wav) > PADDED_LENGTH:
        raise ValueError(f"Audio is longer than expected: {source}")
    if len(wav) < PADDED_LENGTH:
        wav = np.concatenate((np.zeros(PADDED_LENGTH - len(wav)), wav))
    mel = librosa.feature.melspectrogram(y=wav, sr=SAMPLE_RATE, **MEL_PARAMETERS)
    log_mel = librosa.power_to_db(mel)
    np.save(destination, log_mel)
    return str(destination)


def compute_mels(data_dir: Path, num_workers: int, overwrite: bool) -> None:
    metadata = pd.read_csv(data_dir / "metadata" / "UrbanSound8K.csv")
    for fold in range(1, 11):
        (data_dir / "melTALNet" / f"fold{fold}").mkdir(parents=True, exist_ok=True)
    rows = list(metadata.itertuples(index=False))
    worker = partial(compute_one_mel, data_dir=data_dir, overwrite=overwrite)
    Parallel(n_jobs=num_workers)(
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
        "librosa": librosa.__version__,
        "numpy": np.__version__,
        "files": len(metadata),
    }
    (data_dir / "preparation.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "UrbanSound8K"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--mel", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.download and not args.mel:
        parser.error("Select --download and/or --mel")
    data_dir = Path(args.data_dir).resolve()
    if args.download:
        download_dataset(data_dir)
    if args.mel:
        compute_mels(data_dir, args.num_workers, args.overwrite)


if __name__ == "__main__":
    main()
