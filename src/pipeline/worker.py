"""Internal process entry point for an isolated E8 worker."""

import argparse

from src.cli import EXPERIMENT_COMMANDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("core", "transfer-stage", "aggregate", *EXPERIMENT_COMMANDS))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()

    if options.operation in EXPERIMENT_COMMANDS:
        EXPERIMENT_COMMANDS[options.operation](options.args)
        return

    if options.operation == "core":
        from src.pipeline.core import main as run
    elif options.operation == "transfer-stage":
        from src.pipeline.transfer import main as run
    else:
        from src.pipeline.aggregate import main as run
    run(options.args)


if __name__ == "__main__":
    main()
