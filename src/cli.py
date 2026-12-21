"""Command-line adapters for training and evaluating E8 experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def corrected(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="e8.py corrected")
    parser.add_argument("--config", required=True)
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--fold", type=int)
    args = parser.parse_args(argv)

    import yaml

    with open(args.config) as file:
        config = yaml.safe_load(file)
    repeats = range(len(config["repeats"])) if args.repeat is None else [args.repeat]
    folds = config["folds"] if args.fold is None else [args.fold]
    if args.repeat is not None and not 0 <= args.repeat < len(config["repeats"]):
        parser.error(f"--repeat must be in [0, {len(config['repeats']) - 1}]")
    invalid_folds = set(folds).difference(config["folds"])
    if invalid_folds:
        parser.error(f"Invalid folds: {sorted(invalid_folds)}")

    from src.experiments.corrected import run

    for repeat in repeats:
        for fold in folds:
            output = run(args.config, repeat, fold)
            print(f"Completed: {output}", flush=True)


def evaluate_core(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="e8.py evaluate")
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--original-dir", default=str(ROOT / "artifacts/original_us8k"))
    parser.add_argument("--output-dir", default=str(ROOT / "artifacts/summary"))
    args = parser.parse_args(argv)

    from src.evaluation.core import evaluate

    evaluate(args.config, args.original_dir, args.output_dir)


def transfer(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="e8.py transfer")
    parser.add_argument("stage", choices=("source", "target"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--variant", required=True, choices=("full", "clean", "random-control"))
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--source-checkpoint")
    args = parser.parse_args(argv)
    if args.stage == "source" and (args.fold is not None or args.source_checkpoint):
        parser.error("Source stage accepts neither --fold nor --source-checkpoint")
    if args.stage == "target" and (args.fold not in range(1, 6) or not args.source_checkpoint):
        parser.error("Target stage requires --fold 1..5 and --source-checkpoint")

    from src.experiments.transfer import run_source, run_target

    if args.stage == "source":
        output = run_source(args.config, args.variant, args.repeat)
    else:
        output = run_target(args.config, args.variant, args.repeat, args.fold, args.source_checkpoint)
    print(f"Completed: {output}", flush=True)


def evaluate_transfer(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="e8.py evaluate-transfer")
    parser.add_argument("stage", choices=("source", "target"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    from src.evaluation.transfer import evaluate_source, evaluate_target

    function = evaluate_source if args.stage == "source" else evaluate_target
    function(args.config, args.output_dir)


EXPERIMENT_COMMANDS = {
    "corrected": corrected,
    "evaluate": evaluate_core,
    "transfer": transfer,
    "evaluate-transfer": evaluate_transfer,
}
