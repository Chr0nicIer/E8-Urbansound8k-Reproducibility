"""Canonical E8 task runner, multi-GPU coordinator and stage finalizer."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.cli_utils import nonnegative_int, positive_finite_float, positive_int
from src.io_utils import (
    atomic_copy,
    atomic_write,
    file_lock,
    json_fingerprint,
    sha256,
    utc_now,
    write_json,
)
from src.pinned_original import parse_us8k_report_entries
from src.results import (
    SCHEMA_VERSION,
    code_provenance,
    corrected_identity,
    create_release,
    manifest_identity_valid,
    seal_result,
    transfer_identity,
    transfer_provenance,
    valid_corrected,
    valid_source,
    valid_target,
    verify_release,
)

ROOT = Path(__file__).resolve().parents[1]
STAGES = (1, 2, 3)
STAGE1_NAMES = ("original_us8k", "official_corrected", "random_corrected")
RELEASES = {
    1: ("core", "stage1_core.zip"),
    2: ("transfer_source", "stage2_transfer_source.zip"),
    3: ("transfer_target", "stage3_transfer_target.zip"),
}
KIND_STAGE = {"original_us8k": 1, "official_corrected": 1, "random_corrected": 1, "source": 2, "target": 3}


def stage_dir(run_root: str | Path, stage: int) -> Path:
    if stage not in STAGES:
        raise ValueError(f"Unknown stage: {stage}")
    return Path(run_root) / f"stage{stage}"


def release_path(run_root: str | Path, stage: int) -> Path:
    return Path(run_root) / "releases" / RELEASES[stage][1]


def verify_stage_release(run_root: str | Path, stage: int) -> Path:
    archive = release_path(run_root, stage)
    sidecar = archive.with_suffix(archive.suffix + ".sha256")
    expected = sidecar.read_text().split()[0]
    verify_release(archive, expected)
    return archive


@dataclass(frozen=True)
class Task:
    stage: int
    experiment: str
    seed: int
    fold: int
    repeat: int = 0
    variant: str = ""

    @property
    def key(self) -> str:
        if self.experiment == "original_us8k":
            return f"original_us8k:{self.seed}:f{self.fold:02d}"
        if self.stage == 1:
            return f"{self.experiment}:r{self.repeat}:f{self.fold:02d}"
        return f"{self.experiment}:{self.variant}:r{self.repeat}:f{self.fold:02d}"

    @property
    def relative_dir(self) -> Path:
        if self.experiment == "original_us8k":
            return Path("original_us8k") / f"seed_{self.seed}" / f"fold_{self.fold:02d}"
        if self.stage == 1:
            return Path(self.experiment) / f"repeat_{self.repeat:02d}" / f"fold_{self.fold:02d}"
        if self.experiment == "source":
            return Path("transfer_source") / self.variant / f"seed_{self.seed}"
        return Path("transfer_target") / self.variant / f"repeat_{self.repeat:02d}" / f"fold_{self.fold:02d}"

    def directory(self, run_root: str | Path) -> Path:
        return stage_dir(run_root, self.stage) / "results" / self.relative_dir


def _read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"Config root must be a mapping: {path}")
    return value


def load_configs(run_root: str | Path, stage: int, configs_root: str | Path | None = None) -> dict[str, dict[str, Any]]:
    resolved = stage_dir(run_root, stage) / "configs"
    base = Path(configs_root) if configs_root is not None else ROOT / "configs"
    names = STAGE1_NAMES if stage == 1 else ("transfer_esc50",)
    source = resolved if resolved.is_dir() else (base / "stage1" if stage == 1 else base)
    return {name: _read_yaml(source / f"{name}.yaml") for name in names}


def config_fingerprint(run_root: str | Path, stage: int, configs_root: str | Path | None = None) -> str:
    normalized = {}
    for name, original in load_configs(run_root, stage, configs_root).items():
        config = dict(original)
        if stage == 1:
            config["output_dir"] = f"artifacts/{name}"
        else:
            config["source_output_dir"] = "artifacts/transfer_source"
            config["target_output_dir"] = "artifacts/transfer_target"
        if "mlflow" in config:
            config["mlflow"] = {**config["mlflow"], "tracking_uri": "mlruns"}
        normalized[name] = config
    return json_fingerprint(normalized if stage == 1 else normalized["transfer_esc50"])


def materialize_configs(run_root: Path, stage: int, configs_root: Path) -> None:
    destination = stage_dir(run_root, stage) / "configs"
    names = STAGE1_NAMES if stage == 1 else ("transfer_esc50",)
    source = configs_root / "stage1" if stage == 1 else configs_root
    resolved = {}
    for name in names:
        original = _read_yaml(source / f"{name}.yaml")
        config = dict(original)
        if stage == 1:
            if name == "original_us8k":
                pinned = {"patience": 50, "lookahead_alpha": 0.5, "lookahead_k": 5}
                if any(config["training"].get(key) != value for key, value in pinned.items()):
                    raise ValueError("original_us8k patience and Lookahead settings are pinned by the authors' code")
            config["output_dir"] = str((stage_dir(run_root, stage) / "results" / name).resolve())
        else:
            config["source_output_dir"] = str((stage_dir(run_root, 2) / "results/transfer_source").resolve())
            config["target_output_dir"] = str((stage_dir(run_root, 3) / "results/transfer_target").resolve())
        if "mlflow" in config:
            config["mlflow"] = {**config["mlflow"], "tracking_uri": str((run_root / "mlruns").resolve())}
        resolved[name] = config
    for name, config in resolved.items():
        path = destination / f"{name}.yaml"
        if path.exists():
            if _read_yaml(path) != config:
                raise RuntimeError(f"Resolved config changed: {path}; use a new --run-root")
            continue
        atomic_write(path, yaml.safe_dump(config, sort_keys=False))
    manifest = stage_dir(run_root, stage) / "manifest.json"
    payload = {
        "stage": stage,
        "created_utc": utc_now(),
        "result_schema_version": SCHEMA_VERSION,
        "config_fingerprint": config_fingerprint(run_root, stage),
        "code": code_provenance(str(ROOT)),
    }
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved.get("stage") != stage or saved.get("config_fingerprint") != payload["config_fingerprint"]:
            raise RuntimeError(f"Stage manifest mismatch: {manifest}; use a new --run-root")
    else:
        write_json(manifest, payload)


def tasks_for(configs: dict[str, dict[str, Any]], stage: int) -> list[Task]:
    tasks = []
    if stage == 1:
        plan = configs["original_us8k"]
        for seed in plan["seeds"]:
            for fold in plan["folds"]:
                tasks.append(Task(1, "original_us8k", int(seed), int(fold), repeat=-1))
        for name in ("official_corrected", "random_corrected"):
            config = configs[name]
            for repeat, settings in enumerate(config["repeats"]):
                for fold in config["folds"]:
                    tasks.append(Task(1, name, int(settings["train_seed"]), int(fold), repeat))
        return tasks
    config = configs["transfer_esc50"]
    for variant in config["variants"]:
        for repeat, settings in enumerate(config["repeats"]):
            seed = int(settings["train_seed"])
            if stage == 2:
                tasks.append(Task(2, "source", seed, 0, repeat, str(variant)))
            else:
                for fold in config["folds"]:
                    tasks.append(Task(3, "target", seed, int(fold), repeat, str(variant)))
    return tasks


def stage_tasks(run_root: str | Path, stage: int, configs_root: str | Path | None = None) -> list[Task]:
    return tasks_for(load_configs(run_root, stage, configs_root), stage)


def task_config(run_root: str | Path, task: Task) -> dict[str, Any]:
    configs = load_configs(run_root, task.stage)
    return configs[task.experiment if task.stage == 1 else "transfer_esc50"]


@lru_cache(maxsize=128)
def _corrected_split_facts(
    data_dir: str, protocol: str, fold: int, split_seed: int, fraction: float, validation_seed: int
) -> tuple[int, str]:
    from src.data.splits import load_metadata, make_fold_split

    metadata = load_metadata(data_dir)
    split = make_fold_split(metadata, protocol, fold, split_seed, fraction, validation_seed)
    return len(split.test), str(metadata.attrs["metadata_sha256"])


def expected_identity(run_root: str | Path, task: Task) -> dict[str, Any]:
    config = task_config(run_root, task)
    if task.experiment == "original_us8k":
        return {
            "experiment": "original_us8k",
            "protocol": config["protocol"],
            "train_seed": task.seed,
            "fold": task.fold,
            "training_sha256": json_fingerprint(config["training"]),
            "metadata_sha256": sha256(ROOT / config["data_dir"] / "metadata/UrbanSound8K.csv"),
        }
    if task.stage == 1:
        settings = config["repeats"][task.repeat]
        test_size, metadata_sha = _corrected_split_facts(
            str(ROOT / config["data_dir"]), config["protocol"], task.fold,
            int(settings.get("split_seed", 0)), float(config["validation"]["fraction_of_outer_train"]),
            int(task.seed + config["validation"]["seed_offset"]),
        )
        return corrected_identity(config, task.repeat, task.fold, test_size, metadata_sha)
    return transfer_identity(config, task.experiment, task.variant, task.repeat, task.fold, task.seed)


def source_checkpoint(run_root: str | Path, task: Task) -> Path:
    return stage_dir(run_root, 2) / "results/transfer_source" / task.variant / f"seed_{task.seed}/best.pt"


def source_task(task: Task) -> Task:
    return Task(2, "source", task.seed, 0, task.repeat, task.variant)


def expected_provenance(run_root: str | Path, task: Task) -> dict[str, Any]:
    config = task_config(run_root, task)
    esc_sha = sha256(ROOT / config["esc50_data_dir"] / "meta/esc50.csv")
    common = {
        "stage": task.experiment,
        "variant": task.variant,
        "repeat": task.repeat,
        "train_seed": task.seed,
        "esc50_metadata_sha256": esc_sha,
        "training_sha256": json_fingerprint(config["training"]),
    }
    if task.experiment == "source":
        common.update(
            urban_metadata_sha256=sha256(ROOT / config["urban_data_dir"] / "metadata/UrbanSound8K.csv"),
            validation_sha256=json_fingerprint(config["source_validation"]),
        )
    else:
        common.update(
            fold=task.fold,
            source_checkpoint_sha256=sha256(source_checkpoint(run_root, task)),
            validation_sha256=json_fingerprint(config["target_validation"]),
        )
    return transfer_provenance(common)


def valid_task(run_root: str | Path, task: Task, *, manifest: bool = True) -> bool:
    directory = task.directory(run_root)
    try:
        identity = expected_identity(run_root, task)
        if task.experiment == "original_us8k":
            if manifest and not manifest_identity_valid(directory, identity):
                return False
            summary = json.loads((directory / "run.json").read_text())
            entry = (directory / "report-entry.txt").read_text()
            return bool(
                summary.get("complete") is True
                and summary.get("identity") == identity
                and summary.get("train_seed") == task.seed
                and summary.get("fold") == task.fold
                and 0 <= float(summary["test_accuracy"]) <= 1
                and f"US8K fold : {task.fold}" in entry
            )
        if task.stage == 1:
            return valid_corrected(directory, identity, manifest=manifest)
        provenance = expected_provenance(run_root, task)
        if task.experiment == "source":
            return valid_source(directory, provenance, manifest=manifest)
        return source_checkpoint(run_root, task).is_file() and valid_target(directory, provenance, manifest=manifest)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return False


def _process_start(pid: int) -> int:
    text = Path(f"/proc/{pid}/stat").read_text()
    return int(text[text.rfind(")") + 2:].split()[19])


def _pid_alive(pid: Any, started: Any) -> bool:
    if not isinstance(pid, int) or not isinstance(started, int):
        return False
    try:
        return _process_start(pid) == started
    except (OSError, ValueError, IndexError):
        return False


def _kill_group(pid: int, signum: signal.Signals = signal.SIGKILL) -> None:
    try:
        os.killpg(pid, signum)
    except (ProcessLookupError, PermissionError):
        pass


@dataclass(frozen=True)
class Options:
    run_root: Path
    stage: int
    original_python: str
    controlled_python: str
    session_hours: float = 48.0
    worker_id: int = 0
    smoke_test: bool = False

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"Unknown stage: {self.stage}")
        if not math.isfinite(self.session_hours) or self.session_hours <= 0:
            raise ValueError("session_hours must be positive and finite")


class StageRunner:
    def __init__(self, options: Options) -> None:
        self.options = options
        self.run_root = options.run_root.resolve()
        self.stage = options.stage
        self.root = stage_dir(self.run_root, self.stage)
        self.state_path = self.root / "state.json"
        self.catalog = stage_tasks(self.run_root, self.stage)
        self.deadline = time.monotonic() + options.session_hours * 3600
        self.verified: set[str] = set()
        self.smoke_test = options.smoke_test
        self.host_id = f"{os.uname().nodename}:{Path('/proc/sys/kernel/random/boot_id').read_text().strip()}"
        self.claim_id = os.urandom(16).hex()
        self.root.mkdir(parents=True, exist_ok=True)
        with self.lock():
            self.write_state(self.load_state())

    def lock(self) -> Any:
        return file_lock(self.root / "state.lock", f"stage {self.stage} state", blocking=True)

    def load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {
                "result_schema_version": SCHEMA_VERSION,
                "stage": self.stage,
                "config_fingerprint": config_fingerprint(self.run_root, self.stage),
                "created_utc": utc_now(),
                "status": "running",
                "jobs": {},
                **({"smoke_test": True} if self.smoke_test else {}),
            }
        state = json.loads(self.state_path.read_text())
        if state.get("result_schema_version") != SCHEMA_VERSION or state.get("stage") != self.stage:
            raise RuntimeError(f"Unsupported stage state: {self.state_path}")
        if state.get("config_fingerprint") != config_fingerprint(self.run_root, self.stage):
            raise RuntimeError(f"Experiment config changed: {self.state_path}; use a new --run-root")
        keys = {task.key for task in self.catalog}
        state["jobs"] = {key: value for key, value in state.get("jobs", {}).items() if key in keys}
        if self.smoke_test or state.get("smoke_test"):
            self.smoke_test = True
            state["smoke_test"] = True
        return state

    def write_state(self, state: dict[str, Any]) -> None:
        state["updated_utc"] = utc_now()
        write_json(self.state_path, state)

    def update(self, task: Task, fields: dict[str, Any], *, owned: bool = False) -> None:
        with self.lock():
            state = self.load_state()
            if owned and state["jobs"].get(task.key, {}).get("claim_id") != self.claim_id:
                raise RuntimeError(f"Task lease lost: {task.key}")
            state["jobs"].setdefault(task.key, {}).update(fields, heartbeat=fields.get("heartbeat", time.time()))
            self.write_state(state)

    def mark_stage(self, status: str) -> None:
        with self.lock():
            state = self.load_state()
            state["status"] = status
            self.write_state(state)

    def _record_live(self, record: dict[str, Any]) -> bool:
        if record.get("host_id") == self.host_id:
            return _pid_alive(record.get("worker_pid"), record.get("worker_start"))
        heartbeat = record.get("heartbeat")
        return isinstance(heartbeat, (int, float)) and 0 <= time.time() - heartbeat < 180

    def _stop_orphan(self, record: dict[str, Any]) -> None:
        if record.get("host_id") == self.host_id and _pid_alive(record.get("process_pid"), record.get("process_start")):
            _kill_group(int(record["process_pid"]))

    def claim(self, candidates: list[Task]) -> Task | None:
        pending = []
        for task in candidates:
            if task.key in self.verified:
                continue
            if valid_task(self.run_root, task):
                self.verified.add(task.key)
                self.update(task, {"status": "completed", "result": str(task.relative_dir)})
            else:
                pending.append(task)
        with self.lock():
            state = self.load_state()
            for task in pending:
                record = state["jobs"].get(task.key, {})
                if record.get("status") == "completed":
                    continue
                if record.get("status") == "running":
                    if self._record_live(record):
                        continue
                    self._stop_orphan(record)
                try:
                    started = _process_start(os.getpid())
                except OSError:
                    started = None
                state["jobs"][task.key] = {
                    "status": "running",
                    "started_utc": utc_now(),
                    "worker_pid": os.getpid(),
                    "worker_start": started,
                    "host_id": self.host_id,
                    "claim_id": self.claim_id,
                    "heartbeat": time.time(),
                }
                self.write_state(state)
                return task
        return None

    def has_live_workers(self, candidates: list[Task]) -> bool:
        with self.lock():
            state = self.load_state()
        return any(
            state["jobs"].get(task.key, {}).get("status") == "running"
            and self._record_live(state["jobs"][task.key])
            for task in candidates
        )

    def scratch(self, task: Task) -> Path:
        return self.root / "scratch" / f"seed_{task.seed}_fold_{task.fold:02d}" / self.claim_id

    def command(self, task: Task) -> tuple[list[str], Path]:
        if task.experiment == "original_us8k":
            scratch = self.scratch(task)
            (scratch / "original").mkdir(parents=True)
            (scratch / "data/summaries").mkdir(parents=True)
            (scratch / "data/UrbanSound8K").symlink_to(ROOT / "data/UrbanSound8K", target_is_directory=True)
            training = task_config(self.run_root, task)["training"]
            return [
                self.options.original_python, str(ROOT / "scripts/original/run_fold.py"),
                "--dataset", "US8K", "--seed", str(task.seed), "--fold", str(task.fold),
                "--batch_size", str(training["batch_size"]), "--init_lr", str(training["learning_rate"]),
                "--alpha", str(training["mixup_alpha"]), "--max_epochs", str(training["max_epochs"]),
            ], scratch / "original"
        config = self.root / "configs" / f"{task.experiment if self.stage == 1 else 'transfer_esc50'}.yaml"
        command = [
            self.options.controlled_python, "-m", "src.experiment_task",
            "--config", str(config), "--experiment", task.experiment,
            "--repeat", str(task.repeat), "--fold", str(task.fold),
        ]
        if self.stage > 1:
            command += ["--variant", task.variant]
        if task.experiment == "target":
            command += ["--source-checkpoint", str(source_checkpoint(self.run_root, task))]
        return command, ROOT

    def execute(self, task: Task) -> tuple[str, float]:
        directory = task.directory(self.run_root)
        directory.mkdir(parents=True, exist_ok=True)
        command, cwd = self.command(task)
        log_path = directory / "output.log"
        started = time.monotonic()
        with log_path.open("a") as log:
            _ = log.write("\nCommand: " + " ".join(command) + "\n")
            log.flush()
            process = subprocess.Popen(
                command, cwd=cwd, env={**os.environ, "MPLBACKEND": "Agg", "PYTHONHASHSEED": str(task.seed)},
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )

            def register() -> None:
                try:
                    child_start = _process_start(process.pid)
                except OSError:
                    child_start = None
                self.update(task, {"process_pid": process.pid, "process_start": child_start}, owned=True)

            register()
            hit_deadline = False
            try:
                while process.poll() is None:
                    remaining = self.deadline - time.monotonic()
                    if remaining <= 0:
                        hit_deadline = True
                        break
                    try:
                        _ = process.wait(timeout=min(remaining, 30))
                    except subprocess.TimeoutExpired:
                        self.update(task, {}, owned=True)
            finally:
                if process.poll() is None:
                    _kill_group(process.pid, signal.SIGTERM)
                    try:
                        _ = process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        _kill_group(process.pid)
                        _ = process.wait()
                self.update(task, {"process_pid": None, "process_start": None}, owned=True)
        status = "session_limit" if hit_deadline else "success" if process.returncode == 0 else "failed"
        return status, time.monotonic() - started

    def finish_original(self, task: Task) -> None:
        scratch = self.scratch(task)
        report = scratch / "data/summaries/CNN10AllDatasets/logs/report.txt"
        entries = {fold: (accuracy, block) for fold, accuracy, block in parse_us8k_report_entries(report.read_text())}
        if task.fold not in entries:
            raise RuntimeError(f"Fold {task.fold} missing from {report}")
        accuracy, block = entries[task.fold]
        if not 0 <= accuracy <= 1:
            raise RuntimeError(f"Invalid original accuracy in {report}: {accuracy}")
        directory = task.directory(self.run_root)
        atomic_write(directory / "report-entry.txt", block)
        write_json(directory / "run.json", {
            "experiment": "original_us8k", "protocol": task_config(self.run_root, task)["protocol"],
            "train_seed": task.seed, "fold": task.fold, "test_accuracy": accuracy,
            "identity": expected_identity(self.run_root, task), "complete": True,
        })

    def seal(self, task: Task, runtime: float) -> None:
        directory = task.directory(self.run_root)
        if not valid_task(self.run_root, task, manifest=False):
            raise RuntimeError(f"Result validation failed: {task.key}")
        self.update(task, {}, owned=True)
        manifest = seal_result(directory, expected_identity(self.run_root, task), config_fingerprint(self.run_root, self.stage), ROOT)
        if not valid_task(self.run_root, task):
            raise RuntimeError(f"Sealed result validation failed: {task.key}")
        self.verified.add(task.key)
        self.update(task, {
            "status": "completed", "completed_utc": utc_now(), "runtime_seconds": runtime,
            "result": str(task.relative_dir), "manifest_sha256": sha256(manifest),
        }, owned=True)
        if task.experiment == "original_us8k":
            _ = self.assemble_original_report(task.seed)

    def assemble_original_report(self, seed: int) -> Path | None:
        tasks = [task for task in self.catalog if task.experiment == "original_us8k" and task.seed == seed]
        if not tasks or not all(valid_task(self.run_root, task) for task in tasks):
            return None
        destination = stage_dir(self.run_root, 1) / "results/original_us8k" / f"seed_{seed}/report.txt"
        atomic_write(destination, "".join((task.directory(self.run_root) / "report-entry.txt").read_text() for task in tasks))
        return destination

    def preflight(self, candidates: list[Task]) -> None:
        urban = ROOT / "data/UrbanSound8K"
        esc = ROOT / "data/ESC-50"
        if self.stage in (1, 2) and (
            not (urban / "metadata/UrbanSound8K.csv").is_file()
            or len(list(urban.glob("melTALNet/fold*/*.npy"))) != 8732
        ):
            raise RuntimeError("Prepared UrbanSound8K requires metadata and 8732 mel files")
        if self.stage in (2, 3) and (
            not (esc / "meta/esc50.csv").is_file() or len(list(esc.glob("melTALNet/*.npy"))) != 2000
        ):
            raise RuntimeError("Prepared ESC-50 requires metadata and 2000 mel files")
        for task in candidates:
            if task.stage == 1 and task.experiment != "original_us8k":
                _ = expected_identity(self.run_root, task)
            if task.experiment == "target" and (
                not source_checkpoint(self.run_root, task).is_file()
                or not valid_task(self.run_root, source_task(task))
            ):
                raise RuntimeError(f"Stage 3 requires verified Stage 2 result for {task.variant} repeat {task.repeat}")

    def run_worker(self, candidates: list[Task]) -> dict[str, Any]:
        if os.environ.get("E8_PREFLIGHT_DONE") != "1":
            self.preflight(candidates)
        executed = 0
        outcome = "partial"
        while time.monotonic() < self.deadline:
            task = self.claim(candidates)
            if task is None:
                if self.has_live_workers(candidates):
                    time.sleep(1)
                    continue
                break
            print(f"Starting {task.key} on worker {self.options.worker_id}", flush=True)
            status, runtime = self.execute(task)
            if status == "session_limit":
                self.update(task, {"status": "session_limit", "runtime_seconds": runtime}, owned=True)
                outcome = "session_limit"
                break
            if status != "success":
                self.update(task, {"status": "failed", "runtime_seconds": runtime}, owned=True)
                self.mark_stage("failed")
                raise RuntimeError(f"Task failed: {task.key}; see {task.directory(self.run_root) / 'output.log'}")
            if task.experiment == "original_us8k":
                self.finish_original(task)
            self.seal(task, runtime)
            executed += 1
            print(f"Completed {task.key}", flush=True)
        complete = all(valid_task(self.run_root, task) for task in self.catalog)
        if complete:
            _ = self.finalize()
            outcome = "completed"
        summary = {"stage": self.stage, "worker": self.options.worker_id, "executed": executed,
                   "stage_completed": complete, "status": outcome}
        print(json.dumps(summary), flush=True)
        return summary

    def analyze(self) -> None:
        summary = self.root / "results/summary"
        if self.smoke_test:
            write_json(summary / "smoke.json", {"complete": True, "scientific_analysis": "skipped for reduced smoke profile"})
            return
        if self.stage == 1:
            from src.evaluation.core import evaluate

            evaluate([self.root / "configs/official_corrected.yaml", self.root / "configs/random_corrected.yaml"],
                     self.root / "results/original_us8k", summary, project_root=self.run_root)
            _ = subprocess.run([
                self.options.controlled_python, str(ROOT / "scripts/audits/run.py"), "esc50",
                "--output-dir", str(self.root / "results/esc50_audit"),
            ], cwd=ROOT, check=True)
        elif self.stage == 2:
            from src.evaluation.transfer import evaluate_source

            evaluate_source(self.root / "configs/transfer_esc50.yaml", summary, project_root=self.run_root)
            atomic_copy(summary / "transfer_metadata.json", self.root / "transfer_metadata.json")
        else:
            from src.evaluation.transfer import evaluate_target

            evaluate_target(self.root / "configs/transfer_esc50.yaml", summary, project_root=self.run_root)

    def write_environment(self) -> None:
        destination = self.root / "environment"
        destination.mkdir(parents=True, exist_ok=True)
        pythons = [("controlled-pip-freeze.txt", self.options.controlled_python)]
        if self.stage == 1:
            pythons.append(("original-pip-freeze.txt", self.options.original_python))
        for name, python in pythons:
            result = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True, check=False)
            _ = (destination / name).write_text(result.stdout or result.stderr)
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
        _ = (destination / "nvidia-smi.txt").write_text(result.stdout + result.stderr)

    def finalize(self) -> Path | None:
        try:
            with file_lock(self.root / "finalize.lock", f"stage {self.stage} finalization"):
                missing = [task.key for task in self.catalog if not valid_task(self.run_root, task)]
                if missing:
                    raise RuntimeError(f"Stage {self.stage} is incomplete: {len(missing)} missing tasks")
                for task in self.catalog:
                    self.update(task, {"status": "completed", "result": str(task.relative_dir)})
                if self.stage == 1:
                    seeds = {task.seed for task in self.catalog if task.experiment == "original_us8k"}
                    for seed in sorted(seeds):
                        _ = self.assemble_original_report(seed)
                self.analyze()
                self.write_environment()
                destination = release_path(self.run_root, self.stage)
                _ = create_release(self.root, destination, RELEASES[self.stage][0], len(self.catalog))
                _ = verify_stage_release(self.run_root, self.stage)
                self.mark_stage("completed")
                print(f"Stage {self.stage} released: {destination}", flush=True)
                return destination
        except RuntimeError as error:
            if "locked by another process" in str(error):
                return None
            raise


def stage_status(run_root: str | Path, stage: int, configs_root: str | Path | None = None) -> dict[str, Any]:
    catalog = stage_tasks(run_root, stage, configs_root)
    completed = sum(valid_task(run_root, task) for task in catalog)
    return {"stage": stage, "planned": len(catalog), "completed": completed,
            "complete": completed == len(catalog), "state": str(stage_dir(run_root, stage) / "state.json")}


def visible_gpus(python: str) -> list[str]:
    count = int(subprocess.check_output([python, "-c", "import torch; print(torch.cuda.device_count())"], text=True).strip())
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        return [item.strip() for item in mask.split(",") if item.strip() and item.strip() != "-1"][:count]
    return [str(index) for index in range(count)]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="e8.py run", description=__doc__, allow_abbrev=False)
    _ = result.add_argument("--run-root", type=Path, default=Path("runs/e8-run"))
    _ = result.add_argument("--stage", choices=("all", "1", "2", "3"))
    _ = result.add_argument("--kind", choices=tuple(KIND_STAGE))
    _ = result.add_argument("--variant")
    _ = result.add_argument("--repeat", type=nonnegative_int)
    _ = result.add_argument("--fold", type=positive_int)
    _ = result.add_argument("--seeds", nargs="+", type=nonnegative_int)
    _ = result.add_argument("--num-workers", type=positive_int)
    _ = result.add_argument("--worker-id", type=nonnegative_int)
    _ = result.add_argument("--original-python", default=str(ROOT / ".venv-original/bin/python"))
    _ = result.add_argument("--controlled-python", default=sys.executable)
    _ = result.add_argument("--session-hours", type=positive_finite_float, default=48.0)
    _ = result.add_argument("--configs-root", type=Path)
    _ = result.add_argument("--status", action="store_true")
    _ = result.add_argument("--dry-run", action="store_true")
    _ = result.add_argument("--check", action="store_true")
    _ = result.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    return result


def filtered(tasks: list[Task], args: argparse.Namespace) -> list[Task]:
    return [task for task in tasks
            if (args.kind is None or task.experiment == args.kind)
            and (args.variant is None or task.variant == args.variant)
            and (args.repeat is None or task.repeat == args.repeat)
            and (args.fold is None or task.fold == args.fold)
            and (args.seeds is None or task.seed in args.seeds)]


def options_for(args: argparse.Namespace, stage: int) -> Options:
    return Options(args.run_root, stage, os.path.abspath(args.original_python), os.path.abspath(args.controlled_python),
                   args.session_hours, args.worker_id or 0, args.smoke_test)


def filter_arguments(args: argparse.Namespace) -> list[str]:
    result = []
    for name in ("kind", "variant", "repeat", "fold"):
        value = getattr(args, name)
        if value is not None:
            result += [f"--{name}", str(value)]
    if args.seeds is not None:
        result += ["--seeds", *map(str, args.seeds)]
    return result


def spawn_workers(args: argparse.Namespace, stage: int, count: int) -> None:
    gpus = visible_gpus(args.controlled_python)
    if not gpus:
        raise RuntimeError("PyTorch did not detect a visible GPU")
    workers = min(args.num_workers or len(gpus), count)
    run_root = args.run_root.resolve()
    logs = run_root / "logs" / f"stage{stage}"
    logs.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    processes = []
    try:
        for worker in range(workers):
            remaining = args.session_hours - (time.monotonic() - started) / 3600
            if remaining <= 0:
                raise RuntimeError("Session time limit exhausted before all workers started")
            command = [
                os.path.abspath(args.controlled_python), "-u", str(ROOT / "e8.py"), "run",
                "--run-root", str(run_root), "--stage", str(stage),
                "--original-python", os.path.abspath(args.original_python),
                "--controlled-python", os.path.abspath(args.controlled_python),
                "--worker-id", str(worker), "--num-workers", str(workers),
                "--session-hours", str(remaining), *filter_arguments(args),
            ]
            if args.configs_root is not None:
                command += ["--configs-root", str(args.configs_root.resolve())]
            if args.smoke_test:
                command.append("--smoke-test")
            log_path = logs / f"worker_{worker:02d}.log"
            with log_path.open("a") as log:
                process = subprocess.Popen(command, cwd=ROOT, env={
                    **os.environ, "CUDA_VISIBLE_DEVICES": gpus[worker % len(gpus)], "E8_PREFLIGHT_DONE": "1",
                }, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append((process, log_path))
            print(f"Stage {stage} worker {worker}: GPU {gpus[worker % len(gpus)]}, log {log_path}", flush=True)
        while any(process.poll() is None for process, _ in processes):
            for process, log_path in processes:
                code = process.poll()
                if code not in (None, 0):
                    raise RuntimeError(f"Stage {stage} worker failed with code {code}: {log_path}")
            time.sleep(0.2)
    finally:
        for process, _ in processes:
            if process.poll() is None:
                _kill_group(process.pid, signal.SIGINT)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and any(process.poll() is None for process, _ in processes):
            time.sleep(0.1)
        for process, _ in processes:
            if process.poll() is None:
                _kill_group(process.pid)


def main(argv: list[str] | None = None) -> None:
    cli = parser()
    args = cli.parse_args(argv)
    if sum(bool(value) for value in (args.status, args.dry_run, args.check)) > 1:
        cli.error("choose only one of --status, --dry-run, --check")
    if args.stage is not None:
        stages = list(STAGES) if args.stage == "all" else [int(args.stage)]
    else:
        stages = [KIND_STAGE[args.kind]] if args.kind is not None else list(STAGES)
    if args.kind is not None and KIND_STAGE[args.kind] not in stages:
        cli.error("--kind does not belong to --stage")
    if args.num_workers is not None and args.worker_id is not None and args.worker_id >= args.num_workers:
        cli.error("--worker-id must be less than --num-workers")
    if args.worker_id is not None and len(stages) != 1:
        cli.error("worker mode requires one --stage")
    configs_root = (args.configs_root or ROOT / "configs").resolve()
    try:
        if args.status or args.dry_run or args.check:
            for stage in stages:
                catalog = stage_tasks(args.run_root, stage, configs_root)
                selected = filtered(catalog, args)
                if args.status:
                    print(json.dumps(stage_status(args.run_root, stage, configs_root)))
                elif args.dry_run:
                    for task in selected:
                        print(f"{'completed' if valid_task(args.run_root, task) else 'pending':9s} stage={stage} {task.key}")
                else:
                    missing = [task.key for task in catalog if not valid_task(args.run_root, task)]
                    if missing:
                        raise RuntimeError(f"Stage {stage} incomplete: {len(missing)} missing tasks")
                    _ = verify_stage_release(args.run_root, stage)
                    print(f"Stage {stage}: {len(catalog)} verified tasks; release verified")
            return
        if not Path(args.controlled_python).is_file() or not os.access(args.controlled_python, os.X_OK):
            cli.error(f"Controlled Python is not executable: {args.controlled_python}")
        if args.worker_id is not None:
            stage = stages[0]
            materialize_configs(args.run_root.resolve(), stage, configs_root)
            runner = StageRunner(options_for(args, stage))
            selected = filtered(runner.catalog, args)
            if not selected:
                raise RuntimeError("No tasks selected")
            _ = runner.run_worker(selected)
            return
        if 1 in stages and args.kind in (None, "original_us8k") and (
            not Path(args.original_python).is_file() or not os.access(args.original_python, os.X_OK)
        ):
            cli.error(f"Original Python is not executable: {args.original_python}")
        run_root = args.run_root.resolve()
        run_root.mkdir(parents=True, exist_ok=True)
        with file_lock(run_root / "coordinator.lock", str(run_root)):
            manifest_path = run_root / "manifest.json"
            saved = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            python_paths = {"original": os.path.abspath(args.original_python), "controlled": os.path.abspath(args.controlled_python)}
            if saved.get("python") not in (None, python_paths) or saved.get("configs_root") not in (None, str(configs_root)):
                raise RuntimeError("Python paths or configs-root differ from the saved run manifest")
            write_json(manifest_path, {"layout_version": 3, "python": python_paths, "configs_root": str(configs_root),
                                       "smoke_test": bool(saved.get("smoke_test") or args.smoke_test)})
            for stage in stages:
                if not filtered(stage_tasks(run_root, stage, configs_root), args):
                    raise RuntimeError(f"No tasks selected for stage {stage}")
            for stage in stages:
                materialize_configs(run_root, stage, configs_root)
                runner = StageRunner(options_for(args, stage))
                selected = filtered(runner.catalog, args)
                runner.preflight(selected)
                spawn_workers(args, stage, len(selected))
                unfinished = [task.key for task in selected if not valid_task(run_root, task)]
                if unfinished:
                    raise RuntimeError(f"Selected tasks did not finish: {unfinished[:5]}; resume with the same command")
                if all(valid_task(run_root, task) for task in runner.catalog):
                    _ = runner.finalize()
                    _ = verify_stage_release(run_root, stage)
    except (RuntimeError, OSError, ValueError, TypeError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
