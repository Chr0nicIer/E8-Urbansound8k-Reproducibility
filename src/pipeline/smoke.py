"""Run a compact GPU rehearsal of E8, including an interrupted worker."""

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

import yaml

from src.pipeline.coordinator import ROOT, provision, visible_gpus
from src.pipeline.storage import verify_archive, write_json


RELEASES = {"stage1_core": 3, "stage2_transfer_source": 2, "stage3_transfer_target": 2}
SOURCE_KEY = "source:full:r0:f00"
SOURCE_RESULT = Path("transfer_source/full/seed_42")


def prepare_profile(directory):
    project = provision(directory / "input")
    configs = project / "configs"
    for name in ("original_us8k", "official_corrected", "random_corrected"):
        path = configs / "stage1" / f"{name}.yaml"
        config = yaml.safe_load(path.read_text())
        config["folds"] = [1]
        if name == "original_us8k":
            config["seeds"] = config["seeds"][:1]
        else:
            config["repeats"] = config["repeats"][:1]
            config["training"]["num_workers"] = 0
        config["training"]["max_epochs"] = 1
        path.write_text(yaml.safe_dump(config, sort_keys=False))

    path = configs / "transfer_esc50.yaml"
    config = yaml.safe_load(path.read_text())
    config["variants"] = ["full", "clean"]
    config["repeats"] = config["repeats"][:1]
    config["folds"] = [1]
    config["training"].update(max_epochs=3, num_workers=0)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    (configs / "gpu-smoke.yaml").write_text("smoke_test: true\n")
    return project


def check_release(run, name):
    archive = run / "releases" / f"{name}.zip"
    sidecar = archive.with_suffix(".zip.sha256")
    verify_archive(archive, sidecar.read_text().split()[0])
    with zipfile.ZipFile(archive) as payload:
        release = json.loads(payload.read("RELEASE.json"))
        jobs = json.loads(payload.read("state.json"))["jobs"]
    if (not release.get("smoke_test") or release["completed_jobs"] != RELEASES[name]
            or len(jobs) != RELEASES[name] or any(j["status"] != "completed" for j in jobs.values())):
        raise RuntimeError(f"Unexpected jobs or release type in {archive}")
    return jobs


def children(pid):
    try:
        return [int(child) for child in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except (FileNotFoundError, ProcessLookupError):
        return []


def interrupt_source(coordinator_pid, workdir, checkpoint):
    if not checkpoint.is_file():
        return False
    for worker in children(coordinator_pid):
        for pid in children(worker):
            proc = Path(f"/proc/{pid}")
            try:
                if (proc / "cwd").readlink() != workdir or os.getpgid(pid) != pid:
                    continue
                args = (proc / "cmdline").read_bytes().split(b"\0")
                if args[1:6] != [b"-m", b"src.pipeline.worker", b"transfer", b"source", b"--config"]:
                    continue
                os.killpg(pid, signal.SIGKILL)
            except (FileNotFoundError, ProcessLookupError):
                continue
            print(f"Interrupted Stage 2 worker 00 training process {pid} after a saved epoch", flush=True)
            return True
    return False


def launch(command, project, run, gpus, log, timeout, *, interrupt=False):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus))}
    workdir = run / "workspaces/stage2/worker_00"
    checkpoint = workdir / "artifacts" / SOURCE_RESULT / "resume.pt"
    injected = False
    print(f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}; coordinator log: {log}", flush=True)
    with log.open("w") as stream:
        process = subprocess.Popen(command, cwd=project, env=env, stdout=stream, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"GPU smoke run exceeded its time limit; see {log}")
                if interrupt and not injected:
                    injected = interrupt_source(process.pid, workdir, checkpoint)
                time.sleep(0.25)
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                process.wait(timeout=90)
    return process.returncode, injected


def probe_cuda(python, gpu):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    code = (
        "import torch; assert torch.cuda.is_available(); "
        "print(torch.__version__, torch.cuda.get_device_name(0), "
        "(torch.ones(1, device='cuda') + 1).item(), flush=True)"
    )
    subprocess.run([python, "-c", code], env=env, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for logs and temporary smoke artifacts")
    parser.add_argument("--original-python", type=Path, default=ROOT / ".venv-original/bin/python")
    parser.add_argument("--timeout-minutes", type=int, default=45, help="Time limit per coordinator invocation")
    args = parser.parse_args(argv)
    if args.timeout_minutes < 1:
        parser.error("--timeout-minutes must be positive")

    gpus = visible_gpus(sys.executable)[:2]
    if not gpus:
        parser.error("PyTorch did not detect a GPU")
    # Keep the executable inside its venv, even if the path is a symlink.
    original_python = os.path.abspath(args.original_python)
    for gpu in gpus:
        probe_cuda(sys.executable, gpu)
    probe_cuda(original_python, gpus[0])
    if args.output is None:
        (ROOT / "runs").mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="gpu-smoke-", dir=ROOT / "runs"))
    else:
        directory = args.output.resolve()
        directory.mkdir(parents=True, exist_ok=False)
    print(f"GPU smoke output: {directory}", flush=True)

    project = prepare_profile(directory)
    run = directory / "run"
    command = [
        sys.executable, "-u", "e8.py", "run", "--stage", "all", "--run-root", str(run),
        "--original-python", original_python,
    ]
    timeout = args.timeout_minutes * 60
    first_log = directory / "01-interruption.log"
    code, injected = launch(command, project, run, gpus, first_log, timeout, interrupt=True)
    if not injected or code == 0:
        raise RuntimeError(f"Expected a nonzero exit after the deliberate interruption; see {first_log}")
    state = json.loads((run / "stage2/workers/worker_00/state.json").read_text())
    if state["jobs"].get(SOURCE_KEY, {}).get("status") != "failed":
        raise RuntimeError(f"The injected interruption was not recorded as a failed source job; see {first_log}")
    if (run / "releases/stage2_transfer_source.zip").exists() or (run / "stage3").exists():
        raise RuntimeError("An incomplete Stage 2 was released or Stage 3 started after the interruption")
    completed_stage1 = check_release(run, "stage1_core")

    remaining = gpus[1:] or gpus
    second_log = directory / "02-recovery.log"
    code, _ = launch(command, project, run, remaining, second_log, timeout)
    if code:
        raise RuntimeError(f"Coordinator failed during recovery; see {second_log}")
    if check_release(run, "stage1_core") != completed_stage1:
        raise RuntimeError("Previously completed Stage 1 jobs changed during recovery")
    for name in ("stage2_transfer_source", "stage3_transfer_target"):
        check_release(run, name)
    for stage in ("stage1", "stage2", "stage3"):
        for worker in range(len(gpus)):
            path = run / stage / "workers" / f"worker_{worker:02d}" / "state.json"
            state = json.loads(path.read_text())
            if (state["worker_id"], state["num_workers"], state["status"]) != (worker, len(gpus), "completed"):
                raise RuntimeError(f"Worker identity or completion changed during recovery: {path}")
    output = run / "stage2/workers/worker_00/results" / SOURCE_RESULT / "output.log"
    resume_lines = [line for line in output.read_text(errors="replace").splitlines()
                    if line.startswith("Resuming ") and " after epoch " in line]
    if not resume_lines:
        raise RuntimeError(f"No evidence that the failed training resumed from a checkpoint: {output}")
    report = {
        "status": "passed",
        "initial_gpus": gpus,
        "recovery_gpus": remaining,
        "initial_worker_count": len(gpus),
        "completed_jobs": RELEASES,
        "checkpoint_resume": resume_lines[-1],
    }
    write_json(directory / "report.json", report)
    print(f"GPU smoke passed: {directory / 'report.json'}", flush=True)
