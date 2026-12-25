"""Log-mel spectrogram parameters, computation and atomic validated storage."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import librosa
import numpy as np

SAMPLE_RATE = 44100
MEL_PARAMETERS: dict[str, Any] = {
    "n_fft": 2822,
    "hop_length": 1103,
    "n_mels": 64,
    "fmin": 0,
    "fmax": 8000,
}


def compute_log_mel(source: Path, pad_length: int | None = None) -> np.ndarray[Any, Any]:
    wav = librosa.load(source, sr=SAMPLE_RATE)[0]
    if pad_length is not None:
        if len(wav) > pad_length:
            raise ValueError(f"Audio is longer than expected: {source}")
        if len(wav) < pad_length:
            wav = np.concatenate((np.zeros(pad_length - len(wav)), wav))
    mel = librosa.feature.melspectrogram(y=wav, sr=SAMPLE_RATE, **MEL_PARAMETERS)
    return librosa.power_to_db(mel)


def valid_mel(path: Path) -> bool:
    try:
        array = np.load(path, allow_pickle=False)
        return bool(
            array.ndim == 2 and array.shape[0] == 64 and array.shape[1] >= 24
            and np.issubdtype(array.dtype, np.number) and np.isfinite(array).all()
        )
    except (OSError, ValueError, TypeError):
        return False


def ensure_mel(destination: Path, compute: Callable[[], np.ndarray[Any, Any]], overwrite: bool = False) -> None:
    if destination.exists() and not overwrite and valid_mel(destination):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, compute(), allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        if not valid_mel(temporary):
            raise RuntimeError(f"Invalid mel produced: {destination}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
