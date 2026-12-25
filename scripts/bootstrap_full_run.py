#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes.util
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cli_utils import positive_finite_float, positive_int
from src.io_utils import md5sum

ORIGINAL_COMMIT = "e8775f0242cc955e990da33d4e6824dfb0b0546d"
ORIGINAL_URL = "https://github.com/multitel-ai/urban-sound-classification-and-comparison.git"
US8K_URL = "https://zenodo.org/records/1203745/files/UrbanSound8K.tar.gz"
US8K_MD5 = "9aa69802bbf37fb986f71ec1483a196e"


class BootstrapError(RuntimeError):
    pass


def log(message: str) -> None:
    print(f"[bootstrap] {message}", flush=True)


def run_checked(command, *, cwd=ROOT, env=None):
    log("RUN " + " ".join(map(str, command)))
    _ = subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bootstrap two Python environments, mel data and run full E8 stages.",
        allow_abbrev=False,
    )
    _ = p.add_argument("--run-root", type=Path, default=Path("runs/e8-bootstrap-run"))
    _ = p.add_argument("--stage", choices=("all", "1", "2", "3"), default="all")
    _ = p.add_argument("--session-hours", type=positive_finite_float, default=48)
    _ = p.add_argument("--smoke", action="store_true", help="Run the complete reduced GPU smoke after setup")
    _ = p.add_argument("--gpus", type=int, choices=(1, 2, 4), help="Use exactly this many visible GPUs; auto-detect by default")
    _ = p.add_argument("--venv", type=Path, default=Path(".venv"))
    _ = p.add_argument("--original-venv", type=Path, default=Path(".venv-original"))
    _ = p.add_argument("--mel-workers", type=positive_int, default=8)
    _ = p.add_argument("--skip-os-packages", action="store_true")
    _ = p.add_argument("--data-already-prepared", action="store_true")
    _ = p.add_argument("--keep-raw-data", action="store_true")
    _ = p.add_argument("--skip-tests", action="store_true")
    _ = p.add_argument("--setup-only", action="store_true")
    return p


def resolve_under_root(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def install_os_packages(skip: bool) -> None:
    if skip:
        log("OS package installation skipped by flag")
        return
    if (
        all(shutil.which(command) for command in ("curl", "git"))
        and ctypes.util.find_library("sndfile") is not None
    ):
        log("System curl/git/libsndfile already present")
        return
    apt = shutil.which("apt-get")
    if not apt:
        log("apt-get not found; using already installed system libraries")
        return
    prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]
    if prefix and not shutil.which("sudo"):
        raise BootstrapError("OS packages missing and no root/sudo available; use --skip-os-packages after manual install")
    run_checked([*prefix, apt, "update", "-qq"])
    run_checked([
        *prefix, apt, "install", "-y", "-qq", "ca-certificates", "curl", "git",
        "libsndfile1", "libgl1", "rsync", "tmux", "aria2",
    ])


def ensure_uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    local_uv = Path.home() / ".local/bin/uv"
    if local_uv.is_file():
        return str(local_uv)
    log("Installing uv via the official installer")
    run_checked(["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
    found = shutil.which("uv")
    if found:
        return found
    if local_uv.is_file():
        return str(local_uv)
    raise BootstrapError("uv installer finished, but uv executable was not found")


def ensure_original() -> None:
    original = ROOT / "original"
    if not (original / ".git").exists() and (ROOT / ".git").exists():
        run_checked(["git", "submodule", "update", "--init", "original"])
    if not (original / ".git").exists():
        if original.exists() and any(original.iterdir()):
            raise BootstrapError(
                "original/ exists without git metadata and cannot be commit-verified; "
                "use a git clone or move this incomplete directory aside"
            )
        log("Cloning pinned original repository")
        run_checked(["git", "clone", ORIGINAL_URL, str(original)])
        run_checked(["git", "checkout", "--detach", ORIGINAL_COMMIT], cwd=original)
    commit = subprocess.check_output(["git", "-C", str(original), "rev-parse", "HEAD"], text=True).strip()
    if commit != ORIGINAL_COMMIT:
        raise BootstrapError(f"original commit {commit} differs from required {ORIGINAL_COMMIT}")
    diff = subprocess.check_output(["git", "-C", str(original), "diff"], text=True)
    if diff:
        raise BootstrapError("original contains tracked local changes")


def ensure_venv(uv: str, path: Path, python_version: str) -> Path:
    python = path / "bin/python"
    if python.exists():
        version = subprocess.check_output(
            [str(python), "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            text=True,
        ).strip()
        if version != python_version:
            raise BootstrapError(
                f"{python} is Python {version}, expected {python_version}; move the old venv aside first"
            )
    else:
        run_checked([uv, "venv", "--python", python_version, "--seed", str(path)])
    return python


def datasets_ready() -> bool:
    urban = ROOT / "data/UrbanSound8K"
    esc = ROOT / "data/ESC-50"
    return (
        (urban / "metadata/UrbanSound8K.csv").is_file()
        and len(list(urban.glob("melTALNet/fold*/*.npy"))) == 8732
        and (esc / "meta/esc50.csv").is_file()
        and len(list(esc.glob("melTALNet/*.npy"))) == 2000
    )


def fetch_us8k_archive() -> None:
    target = ROOT / "data/UrbanSound8K.tar.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and md5sum(target) == US8K_MD5:
        return
    partial = target.with_name(target.name + ".download")
    partial.unlink(missing_ok=True)
    aria = shutil.which("aria2c")
    if aria:
        log("Downloading UrbanSound8K with aria2c (16 connections)")
        run_checked([
            aria, "-x", "16", "-s", "16", "-k", "32M", "--file-allocation=none",
            "--max-tries", "10", "--retry-wait", "5", "--connect-timeout", "20", "--timeout", "60",
            "-d", str(partial.parent), "-o", partial.name, US8K_URL,
        ])
    else:
        log("aria2c not found; downloading UrbanSound8K with urllib")
        _ = urllib.request.urlretrieve(US8K_URL, partial)
    actual = md5sum(partial)
    if actual != US8K_MD5:
        partial.unlink(missing_ok=True)
        raise BootstrapError(f"UrbanSound8K MD5 mismatch: {actual}")
    os.replace(partial, target)
    partial.with_name(partial.name + ".aria2").unlink(missing_ok=True)


def prepare_data(controlled_python: Path, mel_workers: int, already_prepared: bool, keep_raw: bool) -> None:
    if datasets_ready():
        log("Prepared US8K and ESC-50 mel datasets already present")
        return
    if already_prepared:
        raise BootstrapError("--data-already-prepared was set, but prepared datasets failed the count checks")
    fetch_us8k_archive()
    run_checked([
        controlled_python, ROOT / "e8.py", "prepare", "--download", "--mel",
        "--num-workers", str(mel_workers),
    ])
    run_checked([
        controlled_python, ROOT / "e8.py", "prepare-esc50", "--download", "--mel",
        "--num-workers", str(mel_workers),
    ])
    if not datasets_ready():
        raise BootstrapError("Mel preparation finished without producing complete datasets")
    if not keep_raw:
        urban = ROOT / "data/UrbanSound8K"
        esc = ROOT / "data/ESC-50"
        for raw in (urban / "audio", esc / "audio"):
            if raw.is_dir() and not raw.is_symlink():
                shutil.rmtree(raw)
        for archive in [ROOT / "data/UrbanSound8K.tar.gz", *list((ROOT / "data").glob("ESC-50-*.tar.gz"))]:
            archive.unlink(missing_ok=True)
        log("Raw audio and tar archives removed (mel kept)")


def cuda_probe(python: Path) -> None:
    run_checked([
        python, "-c",
        (
            "import torch; assert torch.cuda.is_available(); "
            "[(print(i, torch.cuda.get_device_name(i), (torch.ones(1, device=f'cuda:{i}')+1).item())) "
            "for i in range(torch.cuda.device_count())]"
        ),
    ])


def pipeline_command(args, controlled_python: Path, original_python: Path, run_root: Path) -> list[str]:
    if getattr(args, "smoke", False):
        command = [str(controlled_python), "-u", str(ROOT / "e8.py"), "gpu-smoke",
                   "--original-python", str(original_python)]
    else:
        command = [
            str(controlled_python), "-u", str(ROOT / "e8.py"), "run",
            "--stage", args.stage, "--run-root", str(run_root),
            "--original-python", str(original_python), "--controlled-python", str(controlled_python),
            "--session-hours", str(args.session_hours),
        ]
    if getattr(args, "gpus", None) is not None:
        command += ["--gpus" if args.smoke else "--num-workers", str(args.gpus)]
    return command


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.smoke and args.stage != "all":
        parser().error("--smoke always runs all stages; do not pass --stage")
    controlled_venv = resolve_under_root(args.venv)
    original_venv = resolve_under_root(args.original_venv)
    run_root = resolve_under_root(args.run_root)

    log("Step 1/8: system packages")
    install_os_packages(args.skip_os_packages)
    uv = ensure_uv()

    log("Step 2/8: pinned original code")
    ensure_original()

    log("Step 3/8: Python 3.11 and 3.8 via uv")
    run_checked([uv, "python", "install", "3.11"])
    run_checked([uv, "python", "install", "3.8"])

    log("Step 4/8: controlled and original environments")
    controlled_python = ensure_venv(uv, controlled_venv, "3.11")
    original_python = ensure_venv(uv, original_venv, "3.8")
    run_checked([uv, "pip", "install", "--python", str(controlled_python), "-r", str(ROOT / "requirements.txt")])
    run_checked([
        uv, "pip", "install", "--python", str(original_python), "-r",
        str(ROOT / "artifacts/colab/requirements-colab.txt"),
    ])

    log("Step 5/8: CUDA checks")
    cuda_probe(controlled_python)
    if args.stage in ("all", "1"):
        cuda_probe(original_python)

    log("Step 6/8: mel datasets")
    prepare_data(controlled_python, args.mel_workers, args.data_already_prepared, args.keep_raw_data)
    run_checked([original_python, ROOT / "e8.py", "setup"])

    if not args.skip_tests:
        log("Step 7/8: CPU unit tests")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        run_checked([controlled_python, "-m", "unittest", "discover", "-s", "tests"], env=env)
    else:
        log("Step 7/8: unit tests skipped by flag")

    command = pipeline_command(args, controlled_python, original_python, run_root)
    if args.setup_only:
        log("Step 8/8: setup-only complete; training command would be:")
        log(" ".join(command))
        return

    log(f"Step 8/8: replacing bootstrap with {'GPU smoke' if args.smoke else 'full E8 run'} (execv)")
    os.execv(str(controlled_python), command)


if __name__ == "__main__":
    main()
