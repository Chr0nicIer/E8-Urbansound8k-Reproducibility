"""Result identity, validation, provenance and release archives."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import zipfile
from collections.abc import Generator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from src.io_utils import (
    atomic_write,
    file_lock,
    json_fingerprint,
    sha256,
    utc_now,
    write_json,
)

MANIFEST_NAME = "result_manifest.json"
SCHEMA_VERSION = 2
CORRECTED_FILES = (
    "best.pt",
    "environment.txt",
    "history.csv",
    "predictions.csv",
    "run.json",
    "split.csv",
    "split_audit.json",
)
RELEASE_RESULT_FILES = {
    *CORRECTED_FILES,
    MANIFEST_NAME,
    "source_manifest.json",
    "report-entry.txt",
    "report.txt",
}


def corrected_identity(
    config: dict[str, Any], repeat: int, fold: int, test_size: int, metadata_sha256: str
) -> dict[str, Any]:
    settings = config["repeats"][repeat]
    return {
        "artifact_schema": 2,
        "experiment": config["experiment"],
        "protocol": config["protocol"],
        "repeat": repeat,
        "fold": fold,
        "train_seed": settings["train_seed"],
        "split_seed": settings.get("split_seed", 0),
        "validation_seed": settings["train_seed"] + config["validation"]["seed_offset"],
        "test_size": test_size,
        "training_sha256": json_fingerprint(config["training"]),
        "validation_sha256": json_fingerprint(config["validation"]),
        "metadata_sha256": metadata_sha256,
    }


def transfer_identity(
    config: dict[str, Any], stage: str, variant: str, repeat: int, fold: int, seed: int
) -> dict[str, Any]:
    return {
        "stage": stage,
        "variant": variant,
        "repeat": repeat,
        "fold": fold,
        "train_seed": seed,
        "training_sha256": json_fingerprint(config["training"]),
    }


def transfer_provenance(provenance: dict[str, Any]) -> dict[str, Any]:
    return {**provenance, "identity_sha256": json_fingerprint(provenance)}


@contextmanager
def output_lock(output_dir: Path) -> Generator[None, None, None]:
    with file_lock(output_dir.parent / f"{output_dir.name}.lock", str(output_dir)):
        yield


def read_summary(output_dir: Path) -> dict[str, Any] | None:
    try:
        value = json.loads((output_dir / "run.json").read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def guard_matching_summary(output_dir: Path, key: str, expected: Any) -> None:
    if not (output_dir / "run.json").exists():
        return
    summary = read_summary(output_dir)
    if summary is None or summary.get(key) != expected:
        raise RuntimeError(
            f"Result directory contains a different or invalid run: {output_dir}. "
            "Use another output directory or explicitly remove the stale result."
        )


def _sealed_entries(directory: Path) -> dict[str, dict[str, Any]]:
    entries = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name in {MANIFEST_NAME, "resume.pt", "output.log"}:
            continue
        if path.name.endswith((".tmp", ".lock")):
            continue
        relative = path.relative_to(directory).as_posix()
        entries[relative] = {"sha256": sha256(path), "size": path.stat().st_size}
    return entries


@lru_cache(maxsize=4)
def code_provenance(root: str) -> dict[str, Any]:
    project = Path(root)
    hashes = {}
    candidates = [project / "e8.py", *project.glob("src/**/*.py"), *project.glob("scripts/**/*.py")]
    candidates.extend(project.glob("scripts/**/*.sh"))
    for path in sorted(set(candidates)):
        if path.is_file() and "__pycache__" not in path.parts:
            hashes[path.relative_to(project).as_posix()] = sha256(path)
    provenance: dict[str, Any] = {"code_tree_sha256": json_fingerprint(hashes)}
    if (project / ".git").exists():
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=project, capture_output=True, text=True, timeout=10, check=False
            )
            status = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=project, capture_output=True, text=True, timeout=10, check=False,
            )
            provenance.update(
                git_commit=commit.stdout.strip() if commit.returncode == 0 else None,
                git_dirty=bool(status.stdout.strip()) if status.returncode == 0 else None,
            )
        except (OSError, subprocess.SubprocessError):
            provenance.update(git_commit=None, git_dirty=None)
    return provenance


def seal_result(
    directory: Path, identity: Any, config_fingerprint: str, project_root: Path
) -> Path:
    files = _sealed_entries(directory)
    if not files:
        raise RuntimeError(f"Cannot seal an empty result directory: {directory}")
    destination = directory / MANIFEST_NAME
    write_json(destination, {
        "manifest_version": 1,
        "result_schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "config_fingerprint": config_fingerprint,
        "identity": identity,
        "code": code_provenance(str(project_root)),
        "files": files,
    })
    _ = verify_result_manifest(directory)
    return destination


def verify_result_manifest(directory: Path) -> dict[str, Any]:
    path = directory / MANIFEST_NAME
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Invalid result manifest: {path}") from error
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != 1:
        raise RuntimeError(f"Unsupported result manifest: {path}")
    if manifest.get("result_schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"Unsupported result schema in {path}")
    expected = manifest.get("files")
    if not isinstance(expected, dict) or not expected:
        raise RuntimeError(f"Result manifest has no files: {path}")
    actual = _sealed_entries(directory)
    if actual != expected:
        raise RuntimeError(f"Result files differ from their manifest: {directory}")
    return manifest


def manifest_valid(directory: Path) -> bool:
    try:
        _ = verify_result_manifest(directory)
    except (OSError, RuntimeError, ValueError):
        return False
    return True


def manifest_identity_valid(directory: Path, expected: dict[str, Any]) -> bool:
    if not manifest_valid(directory):
        return False
    try:
        identity = json.loads((directory / MANIFEST_NAME).read_text()).get("identity")
    except (OSError, ValueError):
        return False
    return isinstance(identity, dict) and all(identity.get(key) == value for key, value in expected.items())


def _prediction_indices(path: Path, size: int, required: set[str]) -> bool:
    try:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if not required.issubset(reader.fieldnames or []):
                return False
            indices = [int(row["source_index"]) for row in reader]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return len(indices) == size and len(indices) == len(set(indices))


def valid_corrected(directory: Path, identity: dict[str, Any], *, manifest: bool = True) -> bool:
    if manifest and not manifest_identity_valid(directory, identity):
        return False
    summary = read_summary(directory)
    return bool(
        summary
        and summary.get("complete") is True
        and summary.get("identity") == identity
        and summary.get("repeat") == identity["repeat"]
        and summary.get("fold") == identity["fold"]
        and summary.get("train_seed") == identity["train_seed"]
        and all((directory / name).is_file() for name in CORRECTED_FILES)
        and _prediction_indices(
            directory / "predictions.csv", identity["test_size"],
            {"fsid_in_development", "fsid_class_in_development"},
        )
    )


def _valid_provenance(summary: dict[str, Any] | None, provenance: dict[str, Any]) -> bool:
    return bool(
        summary and summary.get("complete") is True
        and all(summary.get(key) == value for key, value in provenance.items())
    )


def valid_source(directory: Path, provenance: dict[str, Any], *, manifest: bool = True) -> bool:
    identity = {"stage": "source", "variant": provenance["variant"], "repeat": provenance["repeat"],
                "fold": 0, "train_seed": provenance["train_seed"],
                "training_sha256": provenance["training_sha256"]}
    if manifest and not manifest_identity_valid(directory, identity):
        return False
    required = ("best.pt", "environment.txt", "history.csv", "source_manifest.json", "split.csv")
    try:
        source = json.loads((directory / "source_manifest.json").read_text())
        return bool(
            _valid_provenance(read_summary(directory), provenance)
            and all((directory / name).is_file() for name in required)
            and source["variant"] == provenance["variant"]
            and source["train_seed"] == provenance["train_seed"]
            and source["esc50_metadata_sha256"] == provenance["esc50_metadata_sha256"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def valid_target(directory: Path, provenance: dict[str, Any], *, manifest: bool = True) -> bool:
    identity = {"stage": "target", "variant": provenance["variant"], "repeat": provenance["repeat"],
                "fold": provenance["fold"], "train_seed": provenance["train_seed"],
                "training_sha256": provenance["training_sha256"]}
    if manifest and not manifest_identity_valid(directory, identity):
        return False
    try:
        audit = json.loads((directory / "split_audit.json").read_text())
        return bool(
            _valid_provenance(read_summary(directory), provenance)
            and all((directory / name).is_file() for name in CORRECTED_FILES)
            and audit["test_size"] == 400
            and _prediction_indices(
                directory / "predictions.csv", 400,
                {"urban_overlap", "correct", "src_file", "y_true", "y_pred"},
            )
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _stream_sha(stream: Any) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def verify_release(path: Path, expected_sha256: str | None = None, *, allow_missing_checksums: bool = False) -> None:
    if expected_sha256 is not None and sha256(path) != expected_sha256:
        raise RuntimeError(f"Release SHA-256 mismatch: {path}")
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise RuntimeError(f"Corrupt release member: {path}")
            names = set(archive.namelist())
            if "SHA256SUMS" not in names:
                if allow_missing_checksums:
                    return
                raise RuntimeError(f"Release has no SHA256SUMS: {path}")
            checksums = {}
            for line in archive.read("SHA256SUMS").decode().splitlines():
                digest, name = line.split("  ", 1)
                pure = PurePosixPath(name)
                if len(digest) != 64 or pure.is_absolute() or ".." in pure.parts or str(pure) != name:
                    raise RuntimeError(f"Invalid checksum entry in {path}: {line}")
                if name in checksums:
                    raise RuntimeError(f"Duplicate checksum entry in {path}: {name}")
                checksums[name] = digest
            members = {info.filename for info in archive.infolist() if not info.is_dir() and info.filename != "SHA256SUMS"}
            if set(checksums) != members:
                raise RuntimeError(f"SHA256SUMS coverage mismatch: {path}")
            for name, digest in checksums.items():
                with archive.open(name) as stream:
                    if _stream_sha(stream) != digest:
                        raise RuntimeError(f"Release member checksum mismatch: {path}: {name}")
    except (zipfile.BadZipFile, ValueError) as error:
        raise RuntimeError(f"Invalid release archive: {path}") from error


def create_release(stage_root: Path, destination: Path, stage_name: str, expected_jobs: int) -> str:
    state = json.loads((stage_root / "state.json").read_text())
    jobs = state.get("jobs", {})
    if len(jobs) != expected_jobs or any(job.get("status") != "completed" for job in jobs.values()):
        raise RuntimeError(f"Release requires {expected_jobs} completed jobs: {stage_root}")
    files: list[tuple[Path, Path]] = []
    for name in ("state.json", "manifest.json", "transfer_metadata.json"):
        path = stage_root / name
        if path.is_file():
            files.append((path, Path(name)))
    for directory_name in ("configs", "environment"):
        directory = stage_root / directory_name
        if directory.exists():
            files.extend((path, path.relative_to(stage_root)) for path in directory.rglob("*") if path.is_file())
    results = stage_root / "results"
    for path in results.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(results)
        if path.name in RELEASE_RESULT_FILES or (
            relative.parts[0] in {"summary", "esc50_audit", "split_audits"}
            and path.suffix in {".csv", ".json", ".txt", ".md"}
        ):
            files.append((path, Path("results") / relative))
    metadata = {
        "stage": stage_name,
        "created_utc": utc_now(),
        "completed_jobs": expected_jobs,
        "result_schema_version": SCHEMA_VERSION,
        "config_fingerprint": state["config_fingerprint"],
        "contents": "Metrics, predictions, splits, audits, histories and environment; checkpoints and logs stay in the run directory",
    }
    if state.get("smoke_test"):
        metadata["smoke_test"] = True
    release_bytes = (json.dumps(metadata, indent=2) + "\n").encode()
    checksums = {"RELEASE.json": hashlib.sha256(release_bytes).hexdigest()}
    checksums.update({relative.as_posix(): sha256(path) for path, relative in files})
    checksum_text = "".join(f"{checksums[name]}  {name}\n" for name in sorted(checksums))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("RELEASE.json", release_bytes)
        for path, relative in sorted(files, key=lambda item: item[1].as_posix()):
            archive.write(path, relative.as_posix())
        archive.writestr("SHA256SUMS", checksum_text)
    verify_release(temporary)
    digest = sha256(temporary)
    os.replace(temporary, destination)
    sidecar = destination.with_suffix(destination.suffix + ".sha256")
    atomic_write(sidecar, f"{digest}  {destination.name}\n")
    return digest
