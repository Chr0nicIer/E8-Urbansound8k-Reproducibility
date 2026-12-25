from __future__ import annotations

import argparse
import math
from argparse import Namespace
from typing import Any


def string_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in ("yes", "true", "t", "y", "1"):
        return True
    if lowered in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("expected yes/no, true/false or 1/0")


def build_original_hparams(argv: list[str], defaults: dict[str, Any]) -> Namespace:
    parser = argparse.ArgumentParser(prog="run_fold.py", allow_abbrev=False)
    _ = parser.add_argument("--seed", type=int, required=True)
    _ = parser.add_argument("--fold", type=int, required=True, choices=range(1, 11))
    _ = parser.add_argument("--dataset", choices=("US8K", "ESC50", "SONYCUST"), default="US8K")
    _ = parser.add_argument("--batch_size", type=int, default=defaults["batch_size"])
    _ = parser.add_argument("--init_lr", type=float, default=defaults["init_lr"])
    _ = parser.add_argument("--alpha", type=float, default=defaults["alpha"])
    _ = parser.add_argument("--num_mels", type=int, default=defaults["num_mels"])
    _ = parser.add_argument("--shuffle", type=string_to_bool, default=defaults["shuffle"])
    for name in ("max_epochs", "min_epochs", "max_steps", "min_steps"):
        if name in defaults:
            _ = parser.add_argument(f"--{name}", type=int, default=defaults[name])
    _ = parser.add_argument("--fast_dev_run", action="store_true", default=defaults.get("fast_dev_run", False))
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.dataset == "ESC50" and args.fold > 5:
        parser.error("--fold must be 1..5 for ESC50")
    if args.num_mels != 64:
        parser.error("--num_mels must be 64 for CNN10")

    def option_given(name: str) -> bool:
        return any(token == name or token.startswith(name + "=") for token in argv)

    for name in ("init_lr", "alpha"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name} must be a finite number greater than zero")
    if option_given("--max_epochs") and args.max_epochs < 1:
        parser.error("explicit --max_epochs must be at least 1")
    if option_given("--min_epochs") and args.min_epochs < 0:
        parser.error("explicit --min_epochs must be non-negative")
    if option_given("--max_steps") and args.max_steps != -1 and args.max_steps < 1:
        parser.error("explicit --max_steps must be -1 or at least 1")
    if option_given("--min_steps") and args.min_steps < 0:
        parser.error("explicit --min_steps must be non-negative")
    min_epochs = getattr(args, "min_epochs", None)
    max_epochs = getattr(args, "max_epochs", None)
    if min_epochs is not None and max_epochs is not None and min_epochs > max_epochs:
        parser.error("--min_epochs cannot exceed --max_epochs")

    locked = {
        "dataset", "batch_size", "init_lr", "alpha", "num_mels", "shuffle", "seed",
        "fold", "max_epochs", "min_epochs", "max_steps", "min_steps", "fast_dev_run",
    }
    values = dict(defaults)
    for name in locked:
        if hasattr(args, name):
            values[name] = getattr(args, name)
    return Namespace(**values)
