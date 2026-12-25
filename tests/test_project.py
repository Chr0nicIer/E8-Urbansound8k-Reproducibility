import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml
from typing_extensions import override

from src.data.splits import make_fold_split
from src.data.transfer_splits import make_source_split
from src.evaluation import core as evaluation_core
from src.evaluation import transfer as evaluation_transfer
from src.experiments import corrected
from src.training.checkpoint import (
    atomic_torch_save,
    random_states,
    restore_random_states,
)

ROOT = Path(__file__).resolve().parents[1]


class SplitTests(unittest.TestCase):
    metadata: pd.DataFrame = pd.DataFrame()

    @override
    def setUp(self):
        self.metadata = pd.DataFrame([
            {"fsID": group, "classID": group % 2, "fold": group % 10 + 1,
             "slice_file_name": f"{group}-{clip}.wav", "class": str(group % 2)}
            for group in range(200) for clip in range(2)
        ])

    def test_official_split_keeps_recordings_disjoint(self):
        split = make_fold_split(self.metadata, "official", 1, 42, 0.1, 10042)
        self.assertEqual(len(set(split.train) | set(split.validation) | set(split.test)), len(self.metadata))
        groups = [set(self.metadata.iloc[part]["fsID"]) for part in (split.train, split.validation, split.test)]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])

    def test_clean_excludes_overlap_and_control_matches_size(self):
        overlap = {5, 10, 15, 20, 25, 30}
        train, validation, _ = make_source_split(self.metadata, "clean", overlap, 0.1, 10042)
        control_train, control_validation, _ = make_source_split(self.metadata, "random-control", overlap, 0.1, 10042)
        self.assertFalse(set(self.metadata.iloc[np.concatenate((train, validation))]["fsID"]) & overlap)
        self.assertEqual((len(train), len(validation)), (len(control_train), len(control_validation)))


class CheckpointTests(unittest.TestCase):
    def test_rng_state_round_trip(self):
        state = random_states()
        expected = (random.random(), np.random.random(), torch.rand(1).item())
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "resume.pt"
            atomic_torch_save(state, checkpoint)
            restore_random_states(torch.load(checkpoint, map_location="cpu", weights_only=False))
            observed = (random.random(), np.random.random(), torch.rand(1).item())
            self.assertEqual(observed, expected)
            self.assertFalse(checkpoint.with_suffix(".pt.tmp").exists())


class EvaluationContractTests(unittest.TestCase):
    def test_duplicate_experiment_configs_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "out/repeat_00/fold_01"
            out.mkdir(parents=True)
            pd.DataFrame({
                "source_index": range(8732), "y_true": [0] * 8732, "y_pred": [0] * 8732,
                "fold": [1] * 8732, "train_seed": [42] * 8732, "split_seed": [0] * 8732,
                "fsid_in_train": [False] * 8732, "fsid_in_development": [False] * 8732,
                "fsid_class_in_train": [False] * 8732, "fsid_class_in_development": [False] * 8732,
            }).to_csv(out / "predictions.csv", index=False)
            configs = []
            for index in (1, 2):
                path = root / f"config-{index}.yaml"
                _ = path.write_text(yaml.safe_dump({
                    "experiment": "official_corrected", "output_dir": str(root / "out"),
                    "folds": [1], "repeats": [{"train_seed": 42}],
                }))
                configs.append(path)
            with self.assertRaisesRegex(ValueError, "Duplicate experiment"):
                _ = evaluation_core.load_controlled(configs, project_root=root)

    def write_target_predictions(self, root, variants):
        for variant in variants:
            for fold in range(1, 6):
                out = root / "out" / variant / "repeat_00" / f"fold_{fold:02d}"
                out.mkdir(parents=True, exist_ok=True)
                start = (fold - 1) * 400
                pd.DataFrame({
                    "source_index": range(start, start + 400), "fold": [fold] * 400,
                    "src_file": range(start, start + 400), "y_true": [0] * 400,
                    "y_pred": [0] * 400, "correct": [True] * 400, "urban_overlap": [False] * 400,
                }).to_csv(out / "predictions.csv", index=False)

    def test_target_evaluation_handles_variants_without_random_control(self):
        for variants, expected in ((["full", "clean"], ["full-clean"]), (["full"], [])):
            with self.subTest(variants=variants), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                self.write_target_predictions(root, variants)
                config = {
                    "target_output_dir": str(root / "out"), "variants": variants,
                    "folds": [1, 2, 3, 4, 5], "repeats": [{"train_seed": 42}],
                    "evaluation": {"bootstrap_samples": 5, "bootstrap_seed": 1},
                }
                path = root / "config.yaml"
                _ = path.write_text(yaml.safe_dump(config))
                out = root / "tables"
                evaluation_transfer.evaluate_target(path, out)
                manifest = json.loads((out / "evaluation_manifest.json").read_text())
                self.assertEqual(manifest["primary_comparisons"], expected)

    def test_load_controlled_uses_explicit_project_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "custom/results/repeat_00/fold_01"
            output.mkdir(parents=True)
            size = 8732
            pd.DataFrame({
                "source_index": list(range(size)), "y_true": [0] * size, "y_pred": [0] * size,
                "fold": [1] * size, "train_seed": [42] * size, "split_seed": [0] * size,
                "fsid_in_train": [False] * size, "fsid_in_development": [False] * size,
                "fsid_class_in_train": [False] * size, "fsid_class_in_development": [False] * size,
            }).to_csv(output / "predictions.csv", index=False)
            config_path = root / "anywhere/config.yaml"
            config_path.parent.mkdir()
            _ = config_path.write_text(yaml.safe_dump({
                "experiment": "official_corrected", "output_dir": "custom/results",
                "folds": [1], "repeats": [{"train_seed": 42}],
            }))
            predictions, metrics = evaluation_core.load_controlled([config_path], project_root=root)
            self.assertIn(("official_corrected", 0), predictions)
            self.assertEqual(metrics.iloc[0]["pooled_accuracy"], 1.0)


class ExperimentContractTests(unittest.TestCase):
    def test_stale_corrected_summary_is_not_silently_returned(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = yaml.safe_load((ROOT / "configs/stage1/official_corrected.yaml").read_text())
            config["output_dir"] = "artifacts"
            config_path = root / "config.yaml"
            _ = config_path.write_text(yaml.safe_dump(config))
            output = root / "artifacts/repeat_00/fold_01"
            output.mkdir(parents=True)
            _ = (output / "run.json").write_text(json.dumps({"complete": True, "identity": {"old": True}}))
            split = SimpleNamespace(test=[0, 1, 2], to_frame=lambda metadata: pd.DataFrame())
            metadata = pd.DataFrame()
            metadata.attrs["metadata_sha256"] = "abc"
            with patch.object(corrected, "ROOT", root), patch.object(
                corrected, "load_metadata", return_value=metadata
            ), patch.object(corrected, "make_fold_split", return_value=split), patch.object(
                corrected, "Cnn10"
            ) as model, self.assertRaisesRegex(RuntimeError, "different or invalid run"):
                _ = corrected.run(str(config_path), 0, 1)
            model.assert_not_called()


if __name__ == "__main__":
    _ = unittest.main()
