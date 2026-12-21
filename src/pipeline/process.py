"""Run a training subprocess with periodic synchronization and a deadline."""

import os
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class ProcessResult:
    status: Literal["success", "failed", "session_limit"]
    runtime_seconds: float


def _signal_group(process: subprocess.Popen, signum: signal.Signals) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        # The group may have exited between polling and signaling.
        pass


def _stop_process(process: subprocess.Popen) -> None:
    _signal_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        _signal_group(process, signal.SIGKILL)
        process.wait()
    else:
        # The training process can exit before its data loader children.
        _signal_group(process, signal.SIGKILL)


def run_training_process(
    command: Sequence[str],
    *,
    cwd: Path,
    log_path: Path,
    append_log: bool,
    seed: int,
    deadline: float,
    sync_seconds: float,
    sync_outputs: Callable[[], None],
) -> ProcessResult:
    started = time.monotonic()
    hit_deadline = False
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a" if append_log else "w") as log:
        if append_log:
            log.write("\n")
        log.write("Command: " + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env={**os.environ, "MPLBACKEND": "Agg", "PYTHONHASHSEED": str(seed)},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while process.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    hit_deadline = True
                    break
                try:
                    process.wait(timeout=min(remaining, 60, sync_seconds))
                except subprocess.TimeoutExpired:
                    if time.monotonic() < deadline:
                        sync_outputs()
        finally:
            if hit_deadline or process.poll() is None:
                _stop_process(process)
    sync_outputs()
    status = "session_limit" if hit_deadline else "success" if process.returncode == 0 else "failed"
    return ProcessResult(status=status, runtime_seconds=time.monotonic() - started)
