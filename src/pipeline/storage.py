import hashlib
import json
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def sync_directory(source: Path, destination: Path, *, newer_only: bool = False) -> None:
    if not source.exists():
        return
    for path in source.rglob("*"):
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        target = destination / path.relative_to(source)
        if newer_only and target.exists() and path.stat().st_mtime_ns <= target.stat().st_mtime_ns:
            continue
        atomic_copy(path, target)


def archive_directory(source: Path, destination: Path) -> str:
    temporary = destination.with_name(destination.name + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(source.rglob("*")):
            if path.is_file() and not path.name.endswith(".tmp"):
                archive.write(path, path.relative_to(source.parent))
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise RuntimeError(f"Archive verification failed: {temporary}")
    expected = sha256(temporary)
    os.replace(temporary, destination)
    if sha256(destination) != expected:
        raise RuntimeError(f"Archive copy failed: {destination}")
    return expected


def verify_archive(path: Path, expected_sha256: str | None) -> None:
    if expected_sha256 != sha256(path):
        raise RuntimeError(f"SHA-256 mismatch: {path}")
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise RuntimeError(f"Corrupt ZIP member: {path}")
    except zipfile.BadZipFile as error:
        raise RuntimeError(f"Invalid ZIP: {path}") from error


def archive_matches(path: Path, expected_sha256: str | None) -> bool:
    try:
        verify_archive(path, expected_sha256)
    except (OSError, RuntimeError):
        return False
    return True


def restore_archive(path: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".restore-", dir=destination.parent) as folder:
        staging = Path(folder)
        restored = staging / destination.name
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                target = (staging / member.filename).resolve()
                if not target.is_relative_to(restored):
                    raise RuntimeError(f"Unexpected archive member: {member.filename}")
            archive.extractall(staging)
        if not restored.is_dir():
            raise RuntimeError(f"Missing result directory {destination.name} in {path}")
        if destination.exists():
            shutil.rmtree(destination)
        restored.replace(destination)
