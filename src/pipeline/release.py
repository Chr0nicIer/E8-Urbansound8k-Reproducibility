import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from src.pipeline.storage import sha256

RESULT_NAMES = {
    "run.json",
    "split_audit.json",
    "source_manifest.json",
    "predictions.csv",
    "history.csv",
    "environment.txt",
    "report-entry.txt",
    "report.txt",
}


def create_release(stage: str, combined: Path, destination: Path, expected_jobs: int) -> str:
    state = json.loads((combined / "state.json").read_text())
    completed = sum(record.get("status") == "completed" for record in state.get("jobs", {}).values())
    if completed != expected_jobs:
        raise RuntimeError(f"Release requires {expected_jobs} completed jobs, found {completed}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    files = []
    for name in ("state.json", "manifest.json", "transfer_metadata.json"):
        path = combined / name
        if path.exists():
            files.append((path, Path(name)))
    for directory_name in ("environment", "provenance"):
        directory = combined / directory_name
        if directory.exists():
            files.extend((path, path.relative_to(combined)) for path in directory.rglob("*") if path.is_file())
    results = combined / "results"
    for path in results.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(results)
        if path.name in RESULT_NAMES or (
            relative.parts[0] in {"summary", "esc50_audit"}
            and path.suffix in {".csv", ".json", ".txt", ".md"}
        ):
            files.append((path, Path("results") / relative))
    release_metadata = {
        "stage": stage,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "completed_jobs": completed,
        "contents": "Metrics, predictions, audits, histories and environment; full checkpoints and logs remain on Drive",
        "protocol_fingerprint": state.get("protocol_fingerprint"),
    }
    if (results / "summary/gpu_smoke.json").is_file():
        release_metadata["smoke_test"] = True
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("RELEASE.json", json.dumps(release_metadata, indent=2) + "\n")
        for path, relative in sorted(set(files)):
            archive.write(path, relative)
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Release ZIP verification failed")
    digest = sha256(temporary)
    os.replace(temporary, destination)
    if sha256(destination) != digest:
        raise RuntimeError("Release SHA-256 changed after rename")
    destination.with_suffix(destination.suffix + ".sha256").write_text(f"{digest}  {destination.name}\n")
    print(f"Release: {destination}", flush=True)
    return digest
