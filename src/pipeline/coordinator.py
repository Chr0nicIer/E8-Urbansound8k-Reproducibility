"""Run independent E8 workers on the visible GPUs of one Linux machine."""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import zipfile
from pathlib import Path

from src.pipeline.storage import sha256, utc_now, verify_archive, write_json

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("core", "source", "target")
STAGE_NAMES = dict(zip(STAGES, ("stage1", "stage2", "stage3")))


def visible_gpus(python):
    probe = 'import torch; print(torch.cuda.device_count())'
    count = int(subprocess.check_output([python, "-c", probe], text=True).strip())
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    return list(range(count)) if mask is None else mask.split(",")[:count]


def provision(run):
    snapshot = run / "code"
    if not snapshot.is_dir():
        package = run / "code.zip"
        subprocess.run([sys.executable, str(ROOT / "e8.py"), "bundle", "--output", str(package)], check=True)
        pending = run / "code.tmp"
        pending.mkdir(exist_ok=True)
        with zipfile.ZipFile(package) as archive:
            archive.extractall(pending)
        # Original CNN10 writes to ../data/summaries from its own cwd.
        # Give each worker a real original/ and data/ with shared dataset links.
        shutil.copytree(ROOT / "original", pending / "original", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".git", "__pycache__"))
        data = pending / "data"
        data.mkdir(exist_ok=True)
        available_data = ROOT / "data"
        if available_data.is_dir():
            for source in available_data.iterdir():
                if source.name != "summaries":
                    link = data / source.name
                    if not link.is_symlink():
                        link.symlink_to(source.resolve(), target_is_directory=source.is_dir())
        pending.rename(snapshot)
    return snapshot


def workspace(snapshot, path):
    if not path.is_dir():
        temporary = path.with_suffix(".tmp")
        shutil.copytree(snapshot, temporary, symlinks=True, dirs_exist_ok=True)
        temporary.rename(path)
    return path


def run_workers(commands, log_dir):
    log_dir.mkdir(parents=True, exist_ok=True)
    processes = []
    try:
        for worker, command, directory, gpu in commands:
            log_path = log_dir / f"worker_{worker:02d}.log"
            with log_path.open("a") as log:
                print(f"Worker {worker} on GPU {gpu}: {log_path}", flush=True)
                process = subprocess.Popen(
                    command, cwd=directory,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            processes.append((worker, process, log_path))
        failures = [(worker, log_path) for worker, process, log_path in processes if process.wait()]
        if failures:
            raise RuntimeError(f"Failed workers: {failures}")
    finally:
        for _, process, _ in processes:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
        for _, process, _ in processes:
            process.wait()


def run_stage(stage, run, snapshot, args, gpus, worker_count, *, standard_layout=False):
    common = ["--controlled-python", args.controlled_python, "--num-workers", str(worker_count)]
    stage_name = STAGE_NAMES[stage] if standard_layout else stage
    core = run / ("stage1" if standard_layout else "core")
    transfer = run if standard_layout else run / "transfer"
    layouts = ["--standard-layout"] if standard_layout else []
    workspaces = run / "workspaces"
    if standard_layout:
        workspaces = workspaces / stage_name

    def entry(directory, operation, legacy_command):
        if standard_layout:
            return [args.controlled_python, "-u", "-m", "src.pipeline.worker", operation]
        return [args.controlled_python, "-u", str(directory / "e8.py"), legacy_command]

    commands = []
    for worker in range(worker_count):
        directory = workspace(snapshot, workspaces / f"worker_{worker:02d}")
        if stage == "core":
            base = entry(directory, "core", "pipeline")
            flags = [
                "--drive-root", str(core / "workers" / f"worker_{worker:02d}"),
                "--original-python", args.original_python, "--stage", "all",
            ]
        else:
            base = entry(directory, "transfer-stage", "transfer-pipeline")
            flags = ["--stage", stage, "--drive-root", str(transfer), *layouts]
        command = base + flags + common + ["--worker-id", str(worker), "--session-hours", str(args.session_hours)]
        commands.append((worker, command, directory, gpus[worker % len(gpus)]))
    for offset in range(0, len(commands), len(gpus)):
        run_workers(commands[offset:offset + len(gpus)], run / "worker-logs" / stage_name)

    directory = workspace(snapshot, workspaces / "aggregate")
    if stage == "core":
        command = entry(directory, "aggregate", "aggregate") + [
            "--workers-root", str(core / "workers"), "--combined-root", str(core / "combined"),
            "--original-python", args.original_python, *common,
        ]
    else:
        command = entry(directory, "transfer-stage", "transfer-pipeline") + [
            "--stage", stage, "--drive-root", str(transfer), *layouts, *common,
        ]
    subprocess.run(command + ["--check"], cwd=directory, check=True)
    subprocess.run(command + ([] if stage == "core" else ["--aggregate"]), cwd=directory, check=True)



def _add_run_options(parser, *, default_run_root=None):
    parser.add_argument("--run-root", type=Path, required=default_run_root is None, default=default_run_root)
    parser.add_argument("--original-python", default=str(ROOT / ".venv-original/bin/python"))
    parser.add_argument("--controlled-python", default=sys.executable)
    parser.add_argument("--session-hours", type=float, default=48, help="Time limit per worker invocation")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _add_run_options(parser)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    args = parser.parse_args(argv)
    stages = STAGES if args.stage == "all" else (args.stage,)
    _coordinate(parser, args, stages, standard_layout=False)


def run_main(argv):
    parser = argparse.ArgumentParser(prog="e8.py run", description="Run stages 1–3 in an isolated run directory.")
    _add_run_options(parser, default_run_root=Path("runs/e8-run"))
    parser.add_argument("--stage", choices=("all", "1", "2", "3"), default="all")
    parser.add_argument("--protocol", choices=("official_corrected", "random_corrected"),
                        help="Stage 1 corrected protocol for a single fold")
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--fold", type=int)
    args = parser.parse_args(argv)
    if any(value is not None for value in (args.protocol, args.repeat, args.fold)):
        if args.stage != "1" or any(value is None for value in (args.protocol, args.repeat, args.fold)):
            parser.error("A single fold requires --stage 1, --protocol, --repeat and --fold")
        _run_single_fold(parser, args)
        return
    stages = STAGES if args.stage == "all" else (STAGES[int(args.stage) - 1],)
    _coordinate(parser, args, stages, standard_layout=True)


def _record_manifest(run, snapshot, args, count, mode, stages):
    path = run / "manifest.json"
    manifest = json.loads(path.read_text()) if path.is_file() else {}
    manifest.setdefault("created_utc", utc_now())
    manifest.update({
        "layout_version": 1,
        "mode": mode,
        "num_workers": count,
        "requested_stages": sorted({*manifest.get("requested_stages", ()), *stages}),
        "python": {"original": os.path.abspath(args.original_python), "controlled": os.path.abspath(args.controlled_python)},
        "code": {"path": "code", "zip": "code.zip", "sha256": sha256(run / "code.zip")},
        "configs": {
            str(path.relative_to(snapshot)): sha256(path)
            for path in sorted((snapshot / "configs").rglob("*.yaml"))
        },
        "requirements": {
            str(path.relative_to(snapshot)): sha256(path)
            for path in (snapshot / "requirements.txt", snapshot / "artifacts/colab/requirements-colab.txt")
        },
    })
    write_json(path, manifest)


def _run_single_fold(parser, args):
    run = args.run_root.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "coordinator.lock").open("a") as lock:
        _lock_run(parser, lock)
        manifest = run / "manifest.json"
        if (run / "coordinator.json").exists() or (
            manifest.exists() and json.loads(manifest.read_text()).get("mode") != "single-fold"
        ):
            parser.error("Use a separate --run-root for the single-fold check")
        snapshot = provision(run)
        _record_manifest(run, snapshot, args, 1, "single-fold", ["stage1"])
        directory = workspace(snapshot, run / "stage1" / "single-fold")
        log_path = run / "stage1" / f"{args.protocol}-r{args.repeat:02d}-f{args.fold:02d}.log"
        command = [
            os.path.abspath(args.controlled_python), "-u", "-m", "src.pipeline.worker", "corrected",
            "--config", str(directory / "configs/stage1" / f"{args.protocol}.yaml"),
            "--repeat", str(args.repeat), "--fold", str(args.fold),
        ]
        print(f"Single-fold log: {log_path}", flush=True)
        with log_path.open("a") as log:
            subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(log_path.read_text().splitlines()[-1])


def _lock_run(parser, lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Another coordinator is using this run directory")


def _verify_source_release(run):
    release = run / "releases/stage2_transfer_source.zip"
    sidecar = release.with_suffix(".zip.sha256")
    if not release.is_file() or not sidecar.is_file():
        raise RuntimeError("Stage 3 requires a verified Stage 2 release in the same run directory")
    verify_archive(release, sidecar.read_text().split()[0])


def _coordinate(parser, args, stages, *, standard_layout):
    if args.session_hours <= 0:
        parser.error("--session-hours must be positive")
    args.original_python = os.path.abspath(args.original_python)
    args.controlled_python = os.path.abspath(args.controlled_python)
    if "core" in stages and not os.access(args.original_python, os.X_OK):
        parser.error("--original-python must point to an executable Python")
    run = args.run_root.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "coordinator.lock").open("a") as lock:
        _lock_run(parser, lock)
        manifest = run / ("manifest.json" if standard_layout else "coordinator.json")
        other_manifest = run / ("coordinator.json" if standard_layout else "manifest.json")
        if other_manifest.exists():
            parser.error("Run directory uses the other layout. Continue it with its original command")
        if standard_layout and manifest.exists() and json.loads(manifest.read_text()).get("mode") != "coordinated":
            parser.error("Use a separate --run-root for coordinated training")
        gpus = visible_gpus(args.controlled_python)
        if not gpus:
            parser.error("PyTorch did not detect a visible GPU")
        if manifest.exists():
            count = json.loads(manifest.read_text())["num_workers"]
        else:
            count = len(gpus)
            if not standard_layout:
                write_json(manifest, {"num_workers": count})
        snapshot = provision(run)
        if standard_layout:
            _record_manifest(run, snapshot, args, count, "coordinated", [STAGE_NAMES[stage] for stage in stages])
        for stage in stages:
            if standard_layout and stage == "target":
                _verify_source_release(run)
            run_stage(stage, run, snapshot, args, gpus, count, standard_layout=standard_layout)


if __name__ == "__main__":
    main()
