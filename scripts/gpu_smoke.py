"""Rehearse all stages, parallel workers and checkpoint recovery on real GPUs."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli_utils import positive_int
from src.io_utils import sha256, write_json
from src.results import verify_release, verify_result_manifest
from src.runner import visible_gpus

EXPECTED = {"stage1_core": 3, "stage2_transfer_source": 2, "stage3_transfer_target": 2}
SOURCE_RESULT = Path("transfer_source/full/seed_42")


def prepare_profile(directory: Path) -> Path:
    configs = directory / "configs"
    (configs / "stage1").mkdir(parents=True)
    for name in ("original_us8k", "official_corrected", "random_corrected"):
        config = yaml.safe_load((ROOT / "configs/stage1" / f"{name}.yaml").read_text())
        config["folds"] = [1]
        if name == "original_us8k":
            config["seeds"] = config["seeds"][:1]
        else:
            config["repeats"] = config["repeats"][:1]
            config["training"]["num_workers"] = 0
        config["training"]["max_epochs"] = 1
        _ = (configs / "stage1" / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    config = yaml.safe_load((ROOT / "configs/transfer_esc50.yaml").read_text())
    config.update(variants=["full", "clean"], repeats=config["repeats"][:1], folds=[1])
    config["training"].update(max_epochs=3, num_workers=0)
    _ = (configs / "transfer_esc50.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return configs


def check_release(run: Path, name: str) -> dict[str, Any]:
    archive = run / "releases" / f"{name}.zip"
    sidecar = archive.with_suffix(".zip.sha256")
    verify_release(archive, sidecar.read_text().split()[0])
    with zipfile.ZipFile(archive) as payload:
        release = json.loads(payload.read("RELEASE.json"))
        jobs = json.loads(payload.read("state.json"))["jobs"]
    if not release.get("smoke_test") or release["completed_jobs"] != EXPECTED[name]:
        raise RuntimeError(f"Unexpected smoke release: {archive}")
    if len(jobs) != EXPECTED[name] or any(job["status"] != "completed" for job in jobs.values()):
        raise RuntimeError(f"Unexpected jobs in {archive}")
    return {
        key: {field: job.get(field) for field in ("status", "result", "manifest_sha256")}
        for key, job in jobs.items()
    }


def children(pid: int) -> list[int]:
    try:
        return [int(value) for value in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except (FileNotFoundError, ProcessLookupError):
        return []


def descendants(pid: int) -> list[int]:
    found, queue = [], [pid]
    while queue:
        current = queue.pop(0)
        direct = children(current)
        found.extend(direct)
        queue.extend(direct)
    return found


def interrupt_source(coordinator: int, checkpoint: Path) -> bool:
    if not checkpoint.is_file():
        return False
    for pid in descendants(coordinator):
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            if len(command) < 3 or command[1:3] != [b"-m", b"src.experiment_task"]:
                continue
            if b"--experiment" not in command or command[command.index(b"--experiment") + 1] != b"source":
                continue
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        print(f"Interrupted source task {pid} after a saved epoch", flush=True)
        return True
    return False


def launch(command: list[str], run: Path, gpus: list[str], log: Path, timeout: int, interrupt: bool) -> tuple[int, bool]:
    checkpoint = run / "stage2/results" / SOURCE_RESULT / "resume.pt"
    injected = False
    with log.open("w") as stream:
        process = subprocess.Popen(command, cwd=ROOT, env={
            **os.environ, "CUDA_VISIBLE_DEVICES": ",".join(gpus),
        }, stdout=stream, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Smoke run timed out; see {log}")
                if interrupt and not injected:
                    injected = interrupt_source(process.pid, checkpoint)
                time.sleep(0.25)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    _ = process.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    process.kill()
                    _ = process.wait()
    return process.returncode, injected


def probe(python: str, gpu: str) -> None:
    code = ("import torch; assert torch.cuda.is_available(); "
            "print(torch.__version__, torch.cuda.get_device_name(0), (torch.ones(1, device='cuda') + 1).item())")
    _ = subprocess.run([python, "-c", code], env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    _ = parser.add_argument("--output", type=Path)
    _ = parser.add_argument("--original-python", type=Path, default=ROOT / ".venv-original/bin/python")
    _ = parser.add_argument("--timeout-minutes", type=positive_int, default=45)
    _ = parser.add_argument("--gpus", type=int, choices=(1, 2, 4), help="Use exactly this many visible GPUs; auto-detect up to four")
    args = parser.parse_args(argv)
    available = visible_gpus(sys.executable)
    if not available:
        parser.error("PyTorch did not detect a GPU")
    if args.gpus is not None and len(available) < args.gpus:
        parser.error(f"Requested {args.gpus} GPUs, but only {len(available)} are visible")
    gpus = available[:args.gpus or 4]
    original = os.path.abspath(args.original_python)
    if not Path(original).is_file() or not os.access(original, os.X_OK):
        parser.error(f"Original Python is not executable: {original}")
    for gpu in gpus:
        probe(sys.executable, gpu)
    probe(original, gpus[0])
    if args.output is None:
        (ROOT / "runs").mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="gpu-smoke-", dir=ROOT / "runs"))
    else:
        directory = args.output.resolve()
        directory.mkdir(parents=True, exist_ok=False)
    configs = prepare_profile(directory)
    run = directory / "run"
    command = [
        sys.executable, "-u", str(ROOT / "e8.py"), "run", "--stage", "all",
        "--run-root", str(run), "--configs-root", str(configs),
        "--original-python", original, "--smoke-test",
    ]
    timeout = args.timeout_minutes * 60
    code, injected = launch(command, run, gpus, directory / "01-interruption.log", timeout, True)
    if not injected or code == 0:
        raise RuntimeError("Expected a deliberate source interruption and nonzero coordinator exit")
    state = json.loads((run / "stage2/state.json").read_text())
    if state["jobs"].get("source:full:r0:f00", {}).get("status") != "failed":
        raise RuntimeError("Interrupted source task was not marked failed")
    if (run / "releases/stage2_transfer_source.zip").exists() or (run / "stage3").exists():
        raise RuntimeError("Incomplete Stage 2 was released or Stage 3 started")
    completed_stage1 = check_release(run, "stage1_core")
    recovery_gpus = gpus[1:] or gpus
    code, _ = launch(command, run, recovery_gpus, directory / "02-recovery.log", timeout, False)
    if code:
        raise RuntimeError("Recovery run failed")
    if check_release(run, "stage1_core") != completed_stage1:
        raise RuntimeError("Completed Stage 1 changed during recovery")
    for name in ("stage2_transfer_source", "stage3_transfer_target"):
        _ = check_release(run, name)
    for stage in (1, 2, 3):
        state = json.loads((run / f"stage{stage}/state.json").read_text())
        if state.get("status") != "completed" or not state.get("smoke_test"):
            raise RuntimeError(f"Stage {stage} is not a completed smoke stage")
        for record in state["jobs"].values():
            _ = verify_result_manifest(run / f"stage{stage}/results" / record["result"])
        release = run / "releases" / EXPECTED_KEYS[stage]
        verify_release(release, sha256(release))
    output = run / "stage2/results" / SOURCE_RESULT / "output.log"
    resumed = [line for line in output.read_text(errors="replace").splitlines()
               if line.startswith("Resuming ") and " after epoch " in line]
    if not resumed:
        raise RuntimeError("No checkpoint resume evidence in source output.log")
    write_json(directory / "report.json", {
        "status": "passed", "initial_gpus": gpus, "recovery_gpus": recovery_gpus,
        "completed_jobs": EXPECTED, "checkpoint_resume": resumed[-1],
    })
    print(f"GPU smoke passed: {directory / 'report.json'}", flush=True)


EXPECTED_KEYS = {1: "stage1_core.zip", 2: "stage2_transfer_source.zip", 3: "stage3_transfer_target.zip"}

if __name__ == "__main__":
    main()
