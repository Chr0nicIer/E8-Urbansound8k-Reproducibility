#!/usr/bin/env python3
"""Single entry point for E8 data preparation, experiments and Colab pipelines."""

from __future__ import annotations

import argparse
import runpy
import shutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path

from src.cli import EXPERIMENT_COMMANDS

ROOT = Path(__file__).resolve().parent
PYTHON_COMMANDS = {
    "prepare": ("scripts/data/prepare_us8k.py", ()),
    "prepare-esc50": ("scripts/data/prepare_esc50.py", ()),
    "original": ("scripts/original/run_fold.py", ()),
    "audit-splits": ("scripts/audits/run.py", ("splits",)),
    "audit-esc50": ("scripts/audits/run.py", ("esc50",)),
    "notebooks": ("scripts/colab/make_staged_notebooks.py", ()),
    "bundle": ("scripts/colab/make_colab_bundle.py", ()),
}
PIPELINE_COMMANDS = {
    "pipeline": "src.pipeline.core",
    "aggregate": "src.pipeline.aggregate",
    "transfer-pipeline": "src.pipeline.transfer",
    "coordinate": "src.pipeline.coordinator",
    "gpu-smoke": "src.pipeline.smoke",
}
SHELL_COMMANDS = {
    "setup": "scripts/original/setup.sh",
    "prepare-original": "scripts/original/prepare.sh",
}


def original_all(seeds: list[str]) -> None:
    original = ROOT / "original"
    for seed in seeds or ["42"]:
        (ROOT / "logs").mkdir(parents=True, exist_ok=True)
        destination = ROOT / "artifacts/original_us8k" / f"seed_{seed}"
        destination.mkdir(parents=True, exist_ok=True)
        log_path = ROOT / "logs" / f"original_us8k_seed_{seed}.log"
        command = [
            sys.executable,
            "model_CNN10_training.py",
            "--dataset",
            "US8K",
            "--seed",
            seed,
        ]
        with log_path.open("w") as log:
            process = subprocess.Popen(
                command,
                cwd=original,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        if status:
            raise RuntimeError(f"Original seed {seed} failed with exit code {status}")
        shutil.copy2(
            ROOT / "data/summaries/CNN10AllDatasets/logs/report.txt",
            destination / "report.txt",
        )
        shutil.copy2(log_path, destination / "output.log")
        (destination / "pip-freeze.txt").write_text(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        )
        (destination / "nvidia-smi.txt").write_text(
            subprocess.check_output(["nvidia-smi"], text=True)
        )


def main() -> None:
    commands = ["run", *SHELL_COMMANDS, "original-all", *PYTHON_COMMANDS, *PIPELINE_COMMANDS, *EXPERIMENT_COMMANDS]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "run":
        from src.pipeline.coordinator import run_main

        run_main(args.args)
        return
    if args.command == "original-all":
        original_all(args.args)
        return
    if args.command in SHELL_COMMANDS:
        script = ROOT / SHELL_COMMANDS[args.command]
        subprocess.run(["bash", str(script), *args.args], cwd=ROOT, check=True)
        return
    if args.command in EXPERIMENT_COMMANDS:
        EXPERIMENT_COMMANDS[args.command](args.args)
        return
    if args.command in PIPELINE_COMMANDS:
        import_module(PIPELINE_COMMANDS[args.command]).main(args.args)
        return
    relative_path, prefix = PYTHON_COMMANDS[args.command]
    script = ROOT / relative_path
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *prefix, *args.args]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
