import sys
from argparse import ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "original"
sys.path.insert(0, str(ORIGINAL))

from pytorch_lightning import Trainer
from model_CNN10_training import CNN10Classifier, main

parser = ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--fold", type=int, required=True, choices=range(1, 11))
parser = CNN10Classifier.add_model_specific_args(parser)
parser = Trainer.add_argparse_args(parser)
hparams = parser.parse_args()

main(hparams, hparams.fold)
