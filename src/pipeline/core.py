import argparse
import ast
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.pipeline.process import run_training_process
from src.pipeline.storage import (
    archive_directory,
    archive_matches,
    atomic_copy,
    restore_archive,
    sync_directory,
    utc_now,
    write_json,
)

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
ORIGINAL = ROOT / "original"
REPORT = ROOT / "data/summaries/CNN10AllDatasets/logs/report.txt"
CONFIG_DIR = ROOT / "configs/stage1"
EXPERIMENTS = ("official_corrected", "random_corrected")
REQUIRED_CORRECTED = {
    "best.pt",
    "environment.txt",
    "history.csv",
    "predictions.csv",
    "run.json",
    "split.csv",
    "split_audit.json",
}


def protocol_fingerprint() -> str:
    paths = (
        "src/data/datasets.py", "src/data/splits.py", "src/experiments/corrected.py",
        "src/training/checkpoint.py", "src/training/fit.py", "src/training/reproducibility.py",
        "src/cli.py", "scripts/original/run_fold.py",
        "original/model_CNN10_training.py", "original/models/panns.py",
        "original/optimizer/lookahead.py", "original/optimizer/ralamb.py",
    )
    digest = hashlib.sha256()
    for path in [*(ROOT / name for name in paths), *sorted(CONFIG_DIR.glob("*.yaml"))]:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def protocol_fingerprints() -> set[str]:
    current = protocol_fingerprint()
    # Exact reviewed layouts that share the Stage 1 result format.
    if current == "26764d8e90bd57533540201a7e5a39ab856a16610c0cdda05397a6562a070266":
        return {
            current,
            "dff38bb2916a5a67c73ce7f6391f4699199525f8f9aaf51da22fd57f4f4e48e0",
            "6ff7f1fd2fe2dfcce5119d648b8400ebef4e9e7c0ab71bb043c88a1322efb3fe",
        }
    return {current}


def parse_report(path: Path) -> dict[int, str]:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    records = {}
    for index, line in enumerate(lines[:-1]):
        if line.startswith("US8K fold :"):
            fold = int(line.split(":")[-1])
            scores = ast.literal_eval(lines[index + 1])
            if not scores or not 0 <= float(scores[0]) <= 1:
                raise ValueError(f"Invalid accuracy in {path}: {scores}")
            records[fold] = f"{line}\n{lines[index + 1]}\n"
    return records


@dataclass(frozen=True)
class Job:
    kind: str
    experiment: str
    repeat: int
    fold: int
    seed: int

    @property
    def key(self) -> str:
        return f"{self.experiment}:{self.repeat}:{self.fold:02d}"

    @property
    def local_dir(self) -> Path:
        if self.kind == "original":
            return ARTIFACTS / "original_us8k" / f"seed_{self.seed}" / f"fold_{self.fold:02d}"
        return ARTIFACTS / self.experiment / f"repeat_{self.repeat:02d}" / f"fold_{self.fold:02d}"

    @property
    def relative_dir(self) -> Path:
        return self.local_dir.relative_to(ARTIFACTS)


def original_plan() -> dict:
    return yaml.safe_load((CONFIG_DIR / "original_us8k.yaml").read_text())


def canonical_jobs() -> list[Job]:
    baseline = original_plan()
    original = [
        Job("original", "original_us8k", seed, fold, seed)
        for seed in baseline["seeds"]
        for fold in baseline["folds"]
    ]
    corrected = []
    for experiment in EXPERIMENTS:
        config = yaml.safe_load((CONFIG_DIR / f"{experiment}.yaml").read_text())
        corrected.extend(
            Job("corrected", experiment, repeat, fold, settings["train_seed"])
            for repeat, settings in enumerate(config["repeats"])
            for fold in config["folds"]
        )
    return original + corrected


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.drive = Path(args.drive_root)
        self.results = self.drive / "results"
        self.archives = self.drive / "archives"
        self.state_path = self.drive / "state.json"
        self.state = self.load_state()
        self.deadline = time.monotonic() + args.session_hours * 3600
        self.stopped_by_deadline = False

    def load_state(self) -> dict:
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            if state.get("protocol_fingerprint") not in protocol_fingerprints():
                raise RuntimeError(
                    "Code/config fingerprint changed. Use a new Drive results directory; "
                    "mixing runs from different protocols is not allowed"
                )
            worker = (state.get("worker_id", 0), state.get("num_workers", 1))
            if worker != (self.args.worker_id, self.args.num_workers):
                raise RuntimeError(
                    f"State belongs to worker {worker[0]}/{worker[1]}, not "
                    f"{self.args.worker_id}/{self.args.num_workers}"
                )
            state["protocol_fingerprint"] = protocol_fingerprint()
            return state
        return {
            "version": 1,
            "protocol_fingerprint": protocol_fingerprint(),
            "worker_id": self.args.worker_id,
            "num_workers": self.args.num_workers,
            "created_utc": utc_now(),
            "status": "running",
            "jobs": {},
        }

    def save_state(self, status: str | None = None) -> None:
        if status:
            self.state["status"] = status
        self.state["updated_utc"] = utc_now()
        write_json(self.state_path, self.state)

    def jobs(self) -> list[Job]:
        return [
            job for index, job in enumerate(canonical_jobs())
            if index % self.args.num_workers == self.args.worker_id
            and (
                self.args.stage in ("all", "analysis")
                or self.args.stage == job.kind
            )
        ]

    def archive_path(self, job: Job) -> Path:
        return self.archives / job.relative_dir.with_suffix(".zip")

    def archive_valid(self, job: Job) -> bool:
        record = self.state["jobs"].get(job.key, {})
        return record.get("status") == "completed" and archive_matches(
            self.archive_path(job), record.get("sha256")
        )

    def restore(self, job: Job) -> None:
        restore_archive(self.archive_path(job), job.local_dir)

    def local_valid(self, job: Job) -> bool:
        directory = job.local_dir
        if job.kind == "original":
            try:
                summary = json.loads((directory / "run.json").read_text())
                accuracy = float(summary["test_accuracy"])
                return (
                    summary["train_seed"] == job.seed
                    and summary["fold"] == job.fold
                    and 0 <= accuracy <= 1
                    and (directory / "report-entry.txt").is_file()
                )
            except (OSError, ValueError, KeyError, TypeError):
                return False
        if not REQUIRED_CORRECTED.issubset({path.name for path in directory.glob("*")}):
            return False
        try:
            summary = json.loads((directory / "run.json").read_text())
            audit = json.loads((directory / "split_audit.json").read_text())
            if summary["repeat"] != job.repeat or summary["fold"] != job.fold:
                return False
            if "outer_train_test_shared_fsid_class_count" not in audit:
                return False
            if (
                job.experiment == "official_corrected"
                and audit["outer_train_test_shared_fsid_class_count"]
            ):
                return False
            with (directory / "predictions.csv").open(newline="") as file:
                reader = csv.DictReader(file)
                required_columns = {"fsid_in_development", "fsid_class_in_development"}
                if not required_columns.issubset(reader.fieldnames or []):
                    return False
                indices = [int(row["source_index"]) for row in reader]
            return len(indices) == audit["test_size"] and len(indices) == len(set(indices))
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def command(self, job: Job) -> tuple[list[str], Path]:
        if job.kind == "original":
            command = [
                os.path.abspath(self.args.original_python),
                str(ROOT / "scripts/original/run_fold.py"),
                "--dataset", "US8K",
                "--seed", str(job.seed),
                "--fold", str(job.fold),
            ]
            if (ROOT / "configs/gpu-smoke.yaml").is_file():
                command += ["--max_epochs", str(original_plan()["training"]["max_epochs"])]
            return command, ORIGINAL
        return [
            os.path.abspath(self.args.controlled_python),
            "-m", "src.pipeline.worker", "corrected",
            "--config", str(ROOT / f"configs/stage1/{job.experiment}.yaml"),
            "--repeat", str(job.repeat),
            "--fold", str(job.fold),
        ], ROOT

    def run_process(self, job: Job) -> str:
        command, cwd = self.command(job)
        log_path = job.local_dir / "output.log"
        result_dir = self.results / job.relative_dir

        def sync_outputs() -> None:
            atomic_copy(log_path, result_dir / "output.log")
            if job.kind == "corrected":
                sync_directory(job.local_dir, result_dir)

        result = run_training_process(
            command,
            cwd=cwd,
            log_path=log_path,
            append_log=False,
            seed=job.seed,
            deadline=self.deadline,
            sync_seconds=self.args.sync_seconds,
            sync_outputs=sync_outputs,
        )
        self.state["jobs"][job.key]["runtime_seconds"] = result.runtime_seconds
        self.stopped_by_deadline = result.status == "session_limit"
        return result.status

    def assemble_original_report(self, seed: int) -> None:
        directory = ARTIFACTS / "original_us8k" / f"seed_{seed}"
        entries = []
        for fold in original_plan()["folds"]:
            path = directory / f"fold_{fold:02d}" / "report-entry.txt"
            if path.exists():
                entries.append(path.read_text())
        if entries:
            temporary = directory / "report.txt.tmp"
            temporary.write_text("".join(entries))
            os.replace(temporary, directory / "report.txt")
            atomic_copy(directory / "report.txt", self.results / "original_us8k" / f"seed_{seed}" / "report.txt")

    def finalize_original(self, job: Job) -> None:
        records = parse_report(REPORT)
        if job.fold not in records:
            raise RuntimeError(f"Fold {job.fold} missing from original report")
        entry = records[job.fold]
        scores = ast.literal_eval(entry.splitlines()[1])
        (job.local_dir / "report-entry.txt").write_text(entry)
        write_json(
            job.local_dir / "run.json",
            {
                "experiment": "original_us8k",
                "protocol": "original_best_on_test",
                "train_seed": job.seed,
                "fold": job.fold,
                "test_accuracy": float(scores[0]),
                "runtime_seconds": self.state["jobs"][job.key]["runtime_seconds"],
            },
        )
        self.assemble_original_report(job.seed)

    def complete(self, job: Job) -> None:
        if not self.local_valid(job):
            raise RuntimeError(f"Result validation failed: {job.key}")
        sync_directory(job.local_dir, self.results / job.relative_dir)
        digest = archive_directory(job.local_dir, self.archive_path(job))
        self.state["jobs"][job.key].update(
            {
                "status": "completed",
                "completed_utc": utc_now(),
                "archive": str(self.archive_path(job).relative_to(self.drive)),
                "sha256": digest,
            }
        )
        self.save_state()
        if job.kind == "corrected":
            sync_directory(ROOT / "mlruns", self.drive / "mlruns")
        print(f"Completed and archived: {job.key}", flush=True)

    def legacy_seed42(self) -> Path:
        if self.args.legacy_root:
            return Path(self.args.legacy_root)
        candidates = (
            self.drive / "original_seed42",
            self.drive.parent / "original_seed42",
            self.drive.parent.parent / "original_seed42",
            self.drive.parent.parent.parent / "original_seed42",
        )
        for candidate in candidates:
            if (candidate / "state.json").exists():
                return candidate
        return candidates[0]

    def import_legacy(self) -> None:
        legacy = self.legacy_seed42()
        state_path = legacy / "state.json"
        if not state_path.exists():
            return
        saved = json.loads(state_path.read_text())
        if saved.get("seed") != 42 or not saved.get("complete"):
            return
        report = parse_report(legacy / "report.txt")
        assigned = set(self.jobs())
        for fold in original_plan()["folds"]:
            job = Job("original", "original_us8k", 42, fold, 42)
            if job not in assigned or self.archive_valid(job):
                continue
            job.local_dir.mkdir(parents=True, exist_ok=True)
            entry = report[fold]
            scores = ast.literal_eval(entry.splitlines()[1])
            if float(scores[0]) != float(saved["accuracies"][str(fold)]):
                raise RuntimeError("Legacy state/report mismatch")
            (job.local_dir / "report-entry.txt").write_text(entry)
            write_json(
                job.local_dir / "run.json",
                {
                    "experiment": "original_us8k",
                    "protocol": "original_best_on_test",
                    "train_seed": 42,
                    "fold": fold,
                    "test_accuracy": float(scores[0]),
                    "imported_from": str(legacy),
                },
            )
            logs = sorted(legacy.glob(f"fold_{fold:02d}_*.log"))
            if logs:
                atomic_copy(logs[-1], job.local_dir / "output.log")
            self.state["jobs"].setdefault(job.key, {})["runtime_seconds"] = None
            self.complete(job)
        self.assemble_original_report(42)
        for name in ("environment-check.log", "nvidia-smi.txt", "pip-freeze.txt", "original-commit.txt", "original-diff.txt"):
            if (legacy / name).exists():
                atomic_copy(legacy / name, self.drive / "environment" / name)

    def preflight(self) -> None:
        metadata = ROOT / "data/UrbanSound8K/metadata/UrbanSound8K.csv"
        if not metadata.exists():
            raise RuntimeError(f"Missing dataset metadata: {metadata}")
        mels = list((ROOT / "data/UrbanSound8K").glob("melTALNet/fold*/*.npy"))
        if len(mels) != 8732:
            raise RuntimeError(f"Expected 8732 mel files, found {len(mels)}")
        for experiment in EXPERIMENTS:
            subprocess.run(
                [
                    os.path.abspath(self.args.controlled_python),
                    str(ROOT / "scripts/audits/run.py"),
                    "splits",
                    "--config", str(ROOT / f"configs/stage1/{experiment}.yaml"),
                ],
                cwd=ROOT,
                check=True,
            )
            source = ARTIFACTS / experiment / "split_audits"
            sync_directory(source, self.results / experiment / "split_audits")
            archive_directory(source, self.archives / experiment / "split_audits.zip")

    def analysis(self) -> None:
        commands = [
            [
                os.path.abspath(self.args.controlled_python),
                "-m", "src.pipeline.worker", "evaluate",
                "--config", str(ROOT / "configs/stage1/official_corrected.yaml"),
                "--config", str(ROOT / "configs/stage1/random_corrected.yaml"),
                "--original-dir", str(ARTIFACTS / "original_us8k"),
                "--output-dir", str(ARTIFACTS / "summary"),
            ],
            [
                os.path.abspath(self.args.controlled_python),
                str(ROOT / "scripts/audits/run.py"),
                "esc50",
            ],
        ]
        for command in commands:
            subprocess.run(command, cwd=ROOT, check=True)
        for name in ("summary", "esc50_audit"):
            sync_directory(ARTIFACTS / name, self.results / name)
            archive_directory(ARTIFACTS / name, self.archives / f"{name}.zip")

    def save_environment(self) -> None:
        destination = self.drive / "environment"
        destination.mkdir(parents=True, exist_ok=True)
        for name, python in (
            ("original-pip-freeze.txt", self.args.original_python),
            ("controlled-pip-freeze.txt", self.args.controlled_python),
        ):
            result = subprocess.run(
                [os.path.abspath(python), "-m", "pip", "freeze"],
                capture_output=True,
                text=True,
                check=True,
            )
            (destination / name).write_text(result.stdout)
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
        (destination / "nvidia-smi.txt").write_text(result.stdout + result.stderr)
        write_json(
            self.drive / "manifest.json",
            {
                "created_utc": utc_now(),
                "protocol_fingerprint": self.state["protocol_fingerprint"],
                "worker_id": self.args.worker_id,
                "num_workers": self.args.num_workers,
                "session_hours": self.args.session_hours,
                "resume_unit": "completed fold; corrected resumes after the last completed epoch",
                "mid_epoch_resume": "corrected_only",
            },
        )

    def run(self) -> None:
        jobs = self.jobs()
        if self.args.status:
            completed = sum(self.archive_valid(job) for job in jobs)
            print(json.dumps({
                "worker_id": self.args.worker_id,
                "num_workers": self.args.num_workers,
                "completed": completed,
                "planned": len(jobs),
                "state": str(self.state_path),
            }, indent=2))
            return
        if self.args.dry_run:
            legacy = self.legacy_seed42() / "state.json"
            for job in jobs:
                imported = job.seed == 42 and job.kind == "original" and legacy.exists()
                status = "completed" if self.archive_valid(job) else "legacy" if imported else "pending"
                print(f"{status:9s} {job.key}")
            return

        self.save_state("running")
        self.save_environment()
        if self.args.stage in ("all", "original"):
            self.import_legacy()
        if self.args.stage == "analysis":
            self.analysis()
            self.save_state("completed")
            return
        self.preflight()
        executed = 0
        for job in jobs:
            if self.archive_valid(job):
                self.restore(job)
                if not self.local_valid(job):
                    raise RuntimeError(f"Archived result failed local validation: {job.key}")
                if job.kind == "original":
                    self.assemble_original_report(job.seed)
                print(f"Skipping verified result: {job.key}", flush=True)
                continue
            if time.monotonic() >= self.deadline or (
                self.args.max_jobs is not None and executed >= self.args.max_jobs
            ):
                break
            if job.kind == "corrected":
                sync_directory(self.results / job.relative_dir, job.local_dir, newer_only=True)
            self.state["jobs"][job.key] = {"status": "running", "started_utc": utc_now()}
            self.save_state()
            print(f"Starting: {job.key}", flush=True)
            status = self.run_process(job)
            if status == "session_limit":
                self.state["jobs"][job.key]["status"] = "session_limit"
                break
            if status != "success":
                self.state["jobs"][job.key]["status"] = "failed"
                self.save_state("failed")
                raise RuntimeError(f"Job failed: {job.key}; see {self.results / job.relative_dir / 'output.log'}")
            if job.kind == "original":
                self.finalize_original(job)
            self.complete(job)
            executed += 1
        complete = all(self.archive_valid(job) for job in jobs)
        if (complete and self.args.stage == "all" and self.args.num_workers == 1
                and not (ROOT / "configs/gpu-smoke.yaml").is_file()):
            self.analysis()
        self.save_state("completed" if complete else "session_limit" if self.stopped_by_deadline else "partial")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-root", required=True, help="Dedicated E8/results directory on Drive")
    parser.add_argument("--original-python", default=str(ROOT / ".venv-original/bin/python"))
    parser.add_argument("--controlled-python", default=sys.executable)
    parser.add_argument("--legacy-root")
    parser.add_argument("--session-hours", type=float, default=11)
    parser.add_argument("--sync-seconds", type=int, default=60)
    parser.add_argument("--stage", choices=("all", "original", "corrected", "analysis"), default="all")
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    if args.session_hours <= 0 or args.sync_seconds <= 0:
        parser.error("Time limits must be positive")
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error("--max-jobs must be positive")
    if args.num_workers < 1 or not 0 <= args.worker_id < args.num_workers:
        parser.error("Require 0 <= worker-id < num-workers")
    if args.stage == "analysis" and args.num_workers != 1:
        parser.error("Final analysis requires the combined single-worker directory")
    Pipeline(args).run()


if __name__ == "__main__":
    main()
