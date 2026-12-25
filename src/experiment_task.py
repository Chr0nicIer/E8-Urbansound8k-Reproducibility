"""Internal subprocess adapter for one controlled or transfer training task."""

from __future__ import annotations

import argparse

from src.experiments.corrected import run as run_corrected
from src.experiments.transfer import run_source, run_target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    _ = parser.add_argument("--config", required=True)
    _ = parser.add_argument("--experiment", required=True,
                            choices=("official_corrected", "random_corrected", "source", "target"))
    _ = parser.add_argument("--variant")
    _ = parser.add_argument("--repeat", type=int, required=True)
    _ = parser.add_argument("--fold", type=int, required=True)
    _ = parser.add_argument("--source-checkpoint")
    args = parser.parse_args(argv)
    if args.repeat < 0:
        parser.error("--repeat must be non-negative")
    if args.experiment in ("official_corrected", "random_corrected"):
        if args.variant is not None or args.source_checkpoint is not None:
            parser.error("Stage 1 tasks do not accept --variant or --source-checkpoint")
        _ = run_corrected(args.config, args.repeat, args.fold)
        return
    if not args.variant:
        parser.error(f"{args.experiment} requires --variant")
    if args.experiment == "source":
        if args.fold != 0 or args.source_checkpoint is not None:
            parser.error("Source tasks use --fold 0 and do not accept --source-checkpoint")
        _ = run_source(args.config, args.variant, args.repeat)
        return
    if not args.source_checkpoint:
        parser.error("Target tasks require --source-checkpoint")
    _ = run_target(args.config, args.variant, args.repeat, args.fold, args.source_checkpoint)


if __name__ == "__main__":
    main()
