import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.pipeline.process import run_training_process
from src.pipeline.storage import (
    archive_directory,
    archive_matches,
    atomic_copy,
    restore_archive,
    sha256,
    sync_directory,
    utc_now,
    write_json,
)

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
CONFIG = ROOT / "configs/transfer_esc50.yaml"
# These versions share the transfer protocol and completed artifact format.
COMPATIBLE_FINGERPRINTS = {
    "85b49d04c75a8fc0b3baf83afcceade562b633f511760a2ac27ebda8886c43e7": {
        "77995329e7d1ce0195f94b57f51f681c1b3e8f722162b0ed5b18c6744b496c81",
        "7232bd325af44c523088c3f0cab1f2c50bfab1279562b5dbdfb56ac1e2f70afb",
    },
    "77995329e7d1ce0195f94b57f51f681c1b3e8f722162b0ed5b18c6744b496c81": {
        "7232bd325af44c523088c3f0cab1f2c50bfab1279562b5dbdfb56ac1e2f70afb",
    },
}
# The packaged Vast transfer protocol uses the same model and artifact schemas.
PRE_REORGANIZATION_TRANSFER = "85b49d04c75a8fc0b3baf83afcceade562b633f511760a2ac27ebda8886c43e7"
COMPATIBLE_FINGERPRINTS["77c74b6d38e73c776764c8e8b5334d386dd22ab09f4dcb065c7014a0178340cd"] = {
    PRE_REORGANIZATION_TRANSFER, *COMPATIBLE_FINGERPRINTS[PRE_REORGANIZATION_TRANSFER],
}
# This version consolidates CLI entry points without changing transfer artifacts.
PRE_CLI_REORGANIZATION = "77c74b6d38e73c776764c8e8b5334d386dd22ab09f4dcb065c7014a0178340cd"
COMPATIBLE_FINGERPRINTS["cdd10dd951be0fd7871b9adb3e69f2a5af52717cde5d2644d2aea0e4c3ca1889"] = {
    PRE_CLI_REORGANIZATION, *COMPATIBLE_FINGERPRINTS[PRE_CLI_REORGANIZATION],
}

# Shared data loading and checkpoint code retain the completed transfer format.
PRE_SRC_REVIEW = "cdd10dd951be0fd7871b9adb3e69f2a5af52717cde5d2644d2aea0e4c3ca1889"
COMPATIBLE_FINGERPRINTS["125471cc563412c9f49e5f2added58b4df2c1665a7465e08867feda22bdc5553"] = {
    PRE_SRC_REVIEW, *COMPATIBLE_FINGERPRINTS[PRE_SRC_REVIEW],
}

# Renaming evaluation CSVs preserves training checkpoints and prediction schemas.
PRE_CSV_RENAME = "125471cc563412c9f49e5f2added58b4df2c1665a7465e08867feda22bdc5553"
COMPATIBLE_FINGERPRINTS["cf747f89ccdbfd18702439a9792fdbdbef06692681a8032d8e23e3034f40c6cf"] = {
    PRE_CSV_RENAME, *COMPATIBLE_FINGERPRINTS[PRE_CSV_RENAME],
}


@dataclass(frozen=True)
class TransferJob:
    stage: str
    variant: str
    repeat: int
    fold: int
    seed: int

    @property
    def key(self):
        return f"{self.stage}:{self.variant}:r{self.repeat}:f{self.fold:02d}"

    @property
    def local_dir(self):
        if self.stage == "source":
            return ARTIFACTS / "transfer_source" / self.variant / f"seed_{self.seed}"
        return ARTIFACTS / "transfer_target" / self.variant / f"repeat_{self.repeat:02d}" / f"fold_{self.fold:02d}"

    @property
    def relative_dir(self):
        return self.local_dir.relative_to(ARTIFACTS)


def jobs_for_stage(stage):
    config = yaml.safe_load(CONFIG.read_text())
    folds = (0,) if stage == "source" else config["folds"]
    return [
        TransferJob(stage, variant, repeat, fold, settings["train_seed"])
        for variant in config["variants"]
        for repeat, settings in enumerate(config["repeats"])
        for fold in folds
    ]


def protocol_fingerprint():
    paths = [
        ROOT / "src/experiments/transfer.py",
        ROOT / "src/evaluation/transfer.py",
        ROOT / "src/training/checkpoint.py",
        ROOT / "src/experiments/corrected.py",
        ROOT / "src/data/splits.py",
        ROOT / "src/data/datasets.py",
        ROOT / "src/data/transfer_splits.py",
        ROOT / "src/training/reproducibility.py",
        ROOT / "src/training/fit.py",
        ROOT / "scripts/data/prepare_us8k.py",
        ROOT / "scripts/data/prepare_esc50.py",
        ROOT / "src/cli.py",
        ROOT / "original/models/panns.py",
        ROOT / "original/optimizer/lookahead.py",
        ROOT / "original/optimizer/ralamb.py",
        CONFIG,
    ]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def stage_directory(drive: Path, stage: str, standard_layout: bool = False) -> Path:
    if standard_layout:
        return drive / {"source": "stage2", "target": "stage3"}[stage]
    return drive / stage


class TransferPipeline:
    def __init__(self, args):
        self.args = args
        self.stage = args.stage
        self.drive = Path(args.drive_root)
        self.standard_layout = getattr(args, 'standard_layout', False)
        self.stage_root = stage_directory(self.drive, self.stage, self.standard_layout)
        self.worker_root = self.stage_root / "workers" / f"worker_{args.worker_id:02d}"
        self.results = self.worker_root / "results"
        self.archives = self.worker_root / "archives"
        self.state_path = self.worker_root / "state.json"
        self.state = self.load_state()
        self.deadline = time.monotonic() + args.session_hours * 3600
        self.stopped_by_deadline = False

    def load_state(self):
        fingerprint = protocol_fingerprint()
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            if (
                state.get("protocol_fingerprint") != fingerprint
                and state.get("protocol_fingerprint") not in COMPATIBLE_FINGERPRINTS.get(fingerprint, ())
            ):
                raise RuntimeError("Transfer code/config changed; use a new Drive transfer directory")
            if (state.get("worker_id"), state.get("num_workers")) != (
                self.args.worker_id,
                self.args.num_workers,
            ):
                raise RuntimeError("Worker identity does not match saved state")
            return state
        return {
            "version": 1,
            "stage": self.stage,
            "protocol_fingerprint": fingerprint,
            "worker_id": self.args.worker_id,
            "num_workers": self.args.num_workers,
            "created_utc": utc_now(),
            "status": "running",
            "jobs": {},
        }

    def save_state(self, status=None):
        if status:
            self.state["status"] = status
        self.state["updated_utc"] = utc_now()
        write_json(self.state_path, self.state)

    def jobs(self):
        return [
            job
            for index, job in enumerate(jobs_for_stage(self.stage))
            if index % self.args.num_workers == self.args.worker_id
        ]

    def archive_path(self, job):
        return self.archives / job.relative_dir.with_suffix(".zip")

    def archive_valid(self, job):
        record = self.state["jobs"].get(job.key, {})
        return record.get("status") == "completed" and archive_matches(
            self.archive_path(job), record.get("sha256")
        )

    def local_valid(self, job):
        directory = job.local_dir
        try:
            summary = json.loads((directory / "run.json").read_text())
            if not summary.get("complete") or summary.get("variant") != job.variant:
                return False
            if summary.get("train_seed") != job.seed or not (directory / "best.pt").is_file():
                return False
            if job.stage == "source":
                manifest = json.loads((directory / "source_manifest.json").read_text())
                return (
                    summary.get("stage") == "source"
                    and manifest["variant"] == job.variant
                    and manifest["train_seed"] == job.seed
                    and (directory / "history.csv").is_file()
                )
            if summary.get("stage") != "target" or summary.get("fold") != job.fold:
                return False
            audit = json.loads((directory / "split_audit.json").read_text())
            with (directory / "predictions.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            return (
                len(rows) == audit["test_size"] == 400
                and len({row["source_index"] for row in rows}) == 400
                and all("urban_overlap" in row for row in rows)
            )
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def restore(self, job):
        restore_archive(self.archive_path(job), job.local_dir)

    def restore_incomplete(self, job):
        source = self.results / job.relative_dir
        if source.exists() and not self.local_valid(job):
            sync_directory(source, job.local_dir, newer_only=True)

    def source_checkpoint(self, job):
        source = TransferJob("source", job.variant, job.repeat, 0, job.seed)
        return source.local_dir / "best.pt"

    def validate_source_stage(self):
        source_combined = stage_directory(self.drive, "source", self.standard_layout) / "combined"
        esc50_hash = sha256(ROOT / "data/ESC-50/meta/esc50.csv")
        metadata_path = source_combined / "transfer_metadata.json"
        if not metadata_path.exists():
            raise RuntimeError("Stage 2 source release is incomplete; finish it before Stage 3")
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("complete_runs") != len(jobs_for_stage("source")):
            raise RuntimeError("Stage 2 must contain all configured source runs")
        state = json.loads((source_combined / "state.json").read_text())
        fingerprint = protocol_fingerprint()
        if state.get("stage") != "source" or state.get("protocol_fingerprint") not in {
            fingerprint, *COMPATIBLE_FINGERPRINTS.get(fingerprint, ()),
        }:
            raise RuntimeError("Stage 2 results use a different transfer protocol")
        for source in jobs_for_stage("source"):
            record = state["jobs"].get(source.key, {})
            archive = source_combined / "archives" / source.relative_dir.with_suffix(".zip")
            if not archive.is_file() or record.get("status") != "completed" or record.get("sha256") != sha256(archive):
                raise RuntimeError(f"Invalid source archive: {archive}")
            source.local_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as file:
                for name in ("best.pt", "source_manifest.json"):
                    destination = source.local_dir / name
                    temporary = destination.with_suffix(destination.suffix + ".tmp")
                    with file.open(f"{source.local_dir.name}/{name}") as content, temporary.open("wb") as output:
                        shutil.copyfileobj(content, output)
                    os.replace(temporary, destination)
            manifest = json.loads((source.local_dir / "source_manifest.json").read_text())
            if (
                manifest.get("variant") != source.variant
                or manifest.get("train_seed") != source.seed
                or manifest.get("esc50_metadata_sha256") != esc50_hash
            ):
                raise RuntimeError(f"Stage 2 source manifest does not match Stage 3 inputs: {source.key}")

    def preflight(self):
        if self.stage == "source":
            urban = ROOT / "data/UrbanSound8K"
            if len(list(urban.glob("melTALNet/fold*/*.npy"))) != 8732:
                raise RuntimeError("Stage 2 requires 8732 prepared US8K mel files")
            if not (urban / "metadata/UrbanSound8K.csv").is_file():
                raise RuntimeError("Stage 2 requires UrbanSound8K metadata")
            if not (ROOT / "data/ESC-50/meta/esc50.csv").exists():
                raise RuntimeError("Stage 2 requires ESC-50 metadata")
        else:
            esc50 = ROOT / "data/ESC-50"
            if not (esc50 / "meta/esc50.csv").is_file():
                raise RuntimeError("Stage 3 requires ESC-50 metadata")
            if len(list(esc50.glob("melTALNet/*.npy"))) != 2000:
                raise RuntimeError("Stage 3 requires 2000 prepared ESC-50 mel files")
            self.validate_source_stage()

    def command(self, job):
        command = [
            os.path.abspath(self.args.controlled_python),
            "-m", "src.pipeline.worker", "transfer",
            self.stage,
            "--config", str(CONFIG),
            "--variant", job.variant,
            "--repeat", str(job.repeat),
        ]
        if self.stage == "target":
            command += ["--fold", str(job.fold), "--source-checkpoint", str(self.source_checkpoint(job))]
        return command

    def run_process(self, job):
        result_dir = self.results / job.relative_dir

        def sync_outputs() -> None:
            sync_directory(job.local_dir, result_dir)

        result = run_training_process(
            self.command(job),
            cwd=ROOT,
            log_path=job.local_dir / "output.log",
            append_log=True,
            seed=job.seed,
            deadline=self.deadline,
            sync_seconds=self.args.sync_seconds,
            sync_outputs=sync_outputs,
        )
        self.state["jobs"][job.key]["runtime_seconds"] = result.runtime_seconds
        self.stopped_by_deadline = result.status == "session_limit"
        return result.status

    def complete(self, job):
        if not self.local_valid(job):
            raise RuntimeError(f"Result validation failed: {job.key}")
        sync_directory(job.local_dir, self.results / job.relative_dir)
        digest = archive_directory(job.local_dir, self.archive_path(job))
        self.state["jobs"][job.key].update(
            {
                "status": "completed",
                "completed_utc": utc_now(),
                "archive": str(self.archive_path(job).relative_to(self.worker_root)),
                "sha256": digest,
            }
        )
        self.save_state()
        sync_directory(ROOT / "mlruns", self.worker_root / "mlruns")
        print(f"Completed and archived: {job.key}", flush=True)

    def save_environment(self):
        destination = self.worker_root / "environment"
        destination.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [os.path.abspath(self.args.controlled_python), "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=True,
        )
        (destination / "pip-freeze.txt").write_text(result.stdout)
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        (destination / "nvidia-smi.txt").write_text(result.stdout + result.stderr)
        write_json(
            self.worker_root / "manifest.json",
            {
                "created_utc": utc_now(),
                "stage": self.stage,
                "protocol_fingerprint": self.state["protocol_fingerprint"],
                "worker_id": self.args.worker_id,
                "num_workers": self.args.num_workers,
                "resume_unit": "completed epoch for transfer; completed job archive",
            },
        )

    def run(self):
        assigned = self.jobs()
        if self.args.status:
            print(json.dumps({
                "stage": self.stage,
                "worker_id": self.args.worker_id,
                "num_workers": self.args.num_workers,
                "completed": sum(self.archive_valid(job) for job in assigned),
                "planned": len(assigned),
                "state": str(self.state_path),
            }, indent=2))
            return
        if self.args.dry_run:
            for job in assigned:
                print(f"{'completed' if self.archive_valid(job) else 'pending':9s} {job.key}")
            return
        self.save_state("running")
        self.save_environment()
        self.preflight()
        executed = 0
        for job in assigned:
            if self.archive_valid(job):
                self.restore(job)
                print(f"Skipping verified result: {job.key}", flush=True)
                continue
            if time.monotonic() >= self.deadline or (
                self.args.max_jobs is not None and executed >= self.args.max_jobs
            ):
                break
            self.restore_incomplete(job)
            self.state["jobs"][job.key] = {"status": "running", "started_utc": utc_now()}
            self.save_state()
            print(f"Starting: {job.key}", flush=True)
            status = self.run_process(job)
            if status == "session_limit":
                self.state["jobs"][job.key]["status"] = "session_limit"
                self.save_state("session_limit")
                break
            if status != "success":
                self.state["jobs"][job.key]["status"] = "failed"
                self.save_state("failed")
                raise RuntimeError(f"Job failed: {job.key}; see {self.results / job.relative_dir / 'output.log'}")
            self.complete(job)
            executed += 1
        complete = all(self.archive_valid(job) for job in assigned)
        self.save_state("completed" if complete else "session_limit" if self.stopped_by_deadline else "partial")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=("source", "target"))
    parser.add_argument("--drive-root", required=True, help="E8/transfer on Drive")
    parser.add_argument("--standard-layout", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--controlled-python", default=sys.executable)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--session-hours", type=float, default=11)
    parser.add_argument("--sync-seconds", type=int, default=60)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Validate inputs and run one CUDA batch")
    args = parser.parse_args(argv)
    if args.num_workers < 1 or not 0 <= args.worker_id < args.num_workers:
        parser.error("Require 0 <= worker-id < num-workers")
    if args.session_hours <= 0 or args.sync_seconds <= 0:
        parser.error("Time limits must be positive")
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error("--max-jobs must be positive")
    if sum((args.check, args.aggregate, args.preflight, args.status, args.dry_run)) > 1:
        parser.error("Choose only one inspection or aggregation mode")
    if args.check or args.aggregate:
        from src.pipeline.aggregate import aggregate_transfer, validate_transfer_workers

        if args.check:
            jobs, _, _ = validate_transfer_workers(
                args.stage, Path(args.drive_root), args.num_workers, standard_layout=args.standard_layout
            )
            print(f"Ready: {len(jobs)} verified {args.stage} jobs")
        else:
            aggregate_transfer(args)
    elif args.preflight:
        TransferPipeline(args).preflight()
        subprocess.run(
            [
                os.path.abspath(args.controlled_python),
                "-c", "import sys; from src.experiments.transfer import smoke_cuda; smoke_cuda(*sys.argv[1:])",
                args.stage, str(CONFIG),
            ],
            cwd=ROOT,
            check=True,
        )
    else:
        TransferPipeline(args).run()


if __name__ == "__main__":
    main()
