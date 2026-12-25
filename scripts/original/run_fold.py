from __future__ import annotations

import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "original"
sys.path.insert(0, str(ORIGINAL))
sys.path.insert(0, str(ROOT))

from model_CNN10_training import CNN10Classifier, main
from pytorch_lightning import Trainer  # pyright: ignore[reportMissingImports]

from src.experiments.original_options import build_original_hparams


def main_cli(argv: list[str] | None = None) -> None:
    defaults_parser = ArgumentParser()
    _ = defaults_parser.add_argument("--seed", type=int, required=True)
    _ = defaults_parser.add_argument("--fold", type=int, required=True)
    defaults_parser = CNN10Classifier.add_model_specific_args(defaults_parser)
    defaults_parser = Trainer.add_argparse_args(defaults_parser)
    defaults = vars(defaults_parser.parse_args(["--seed", "42", "--fold", "1"]))
    hparams = build_original_hparams(sys.argv[1:] if argv is None else argv, defaults)
    main(hparams, hparams.fold)


if __name__ == "__main__":
    main_cli()
