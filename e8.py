#!/usr/bin/env python3
"""E8 experiment runner and environment/data utilities."""

from __future__ import annotations

import argparse
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = {
    "gpu-smoke": ("scripts/gpu_smoke.py", ()),
    "prepare": ("scripts/data/prepare_us8k.py", ()),
    "prepare-esc50": ("scripts/data/prepare_esc50.py", ()),
    "audit-splits": ("scripts/audits/run.py", ("splits",)),
    "audit-esc50": ("scripts/audits/run.py", ("esc50",)),
    "notebooks": ("scripts/colab/make_staged_notebooks.py", ()),
    "bundle": ("scripts/colab/make_colab_bundle.py", ()),
    "bootstrap": ("scripts/bootstrap_full_run.py", ()),
}
SHELL = {"setup": "scripts/original/setup.sh", "prepare-original": "scripts/original/prepare.sh"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    _ = parser.add_argument("command", choices=("run", *SHELL, *SCRIPTS))
    _ = parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "run":
        from src.runner import main as run

        run(args.args)
        return
    if args.command in SHELL:
        command = argparse.ArgumentParser(prog=f"e8.py {args.command}", allow_abbrev=False)
        _ = command.parse_args(args.args)
        env = {**os.environ, "PYTHON": sys.executable}
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        _ = subprocess.run(["bash", str(ROOT / SHELL[args.command])], cwd=ROOT, check=True, env=env)
        return
    relative, prefix = SCRIPTS[args.command]
    script = ROOT / relative
    sys.argv = [str(script), *prefix, *args.args]
    _ = runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
