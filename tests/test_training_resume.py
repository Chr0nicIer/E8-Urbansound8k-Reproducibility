import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml
from typing_extensions import override

from src.data.datasets import DatasetName, MelDataset
from src.data.splits import FoldSplit
from src.results import manifest_valid
from src.training import fit

ROOT = Path(__file__).resolve().parents[1]


class TrainingReviewTests(unittest.TestCase):
    def test_mel_paths_use_dataset_layout_and_keep_index(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            expected = np.arange(12, dtype=np.float32).reshape(3, 4)
            for source, row, relative in (
                ("urban", {"slice_file_name": "clip.wav", "fold": 2, "classID": 3}, "fold2/clip.npy"),
                ("esc50", {"filename": "clip.wav", "target": 3}, "clip.npy"),
            ):
                path = root / "melTALNet" / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, expected)
                dataset = MelDataset(pd.DataFrame([row]), np.array([0]), root, cast(DatasetName, source))
                features, label, index = dataset[0]
                torch.testing.assert_close(features, torch.from_numpy(expected.T))
                self.assertEqual((label, index), (3, 0))

    def test_corrected_resume_matches_uninterrupted_training(self):
        from src.experiments import corrected

        class SmallCNN(torch.nn.Module):
            def __init__(self, classes_num):
                super().__init__()
                self.classifier = torch.nn.Linear(4, classes_num)

            @override
            def forward(self, inputs, lambdas=None):
                return self.classifier(inputs.flatten(start_dim=1)).sigmoid()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mel_dir = root / "dataset/melTALNet/fold1"
            mel_dir.mkdir(parents=True)
            rows = []
            for index in range(9):
                np.save(mel_dir / f"clip{index}.npy", np.full((2, 2), index / 10, dtype=np.float32))
                rows.append({"slice_file_name": f"clip{index}.wav", "fsID": index,
                             "fold": 1, "classID": index % 2, "class": "synthetic"})
            metadata = pd.DataFrame(rows)
            metadata.attrs["metadata_sha256"] = "synthetic"
            split = FoldSplit(np.arange(3), np.arange(3, 6), np.arange(6, 9), {})
            config = yaml.safe_load((ROOT / "configs/stage1/official_corrected.yaml").read_text())
            config["data_dir"] = "dataset"
            config["training"].update(max_epochs=2, patience=2, batch_size=3, num_workers=0, lookahead_k=1)
            config["mlflow"]["tracking_uri"] = "mlruns"
            config_path = root / "config.yaml"

            def configure(output):
                config["output_dir"] = output
                _ = config_path.write_text(yaml.safe_dump(config))

            save = fit.atomic_torch_save

            def stop_after_first_epoch(value, path):
                save(value, path)
                if path.name == "resume.pt" and value["epoch"] == 1:
                    raise RuntimeError("simulated interruption")

            with patch.object(corrected, "ROOT", root), patch.object(
                corrected, "load_metadata", return_value=metadata
            ), patch.object(corrected, "make_fold_split", return_value=split), patch.object(
                corrected, "Cnn10", SmallCNN
            ), patch.object(fit, "mlflow"), patch.object(fit, "environment_text", return_value="CPU"):
                configure("uninterrupted")
                uninterrupted = corrected.run(config_path, 0, 1)
                configure("resumed")
                with patch.object(fit, "atomic_torch_save", side_effect=stop_after_first_epoch), self.assertRaisesRegex(
                    RuntimeError, "simulated interruption"
                ):
                    _ = corrected.run(config_path, 0, 1)
                resumed = corrected.run(config_path, 0, 1)

            self.assertEqual((resumed / "predictions.csv").read_bytes(), (uninterrupted / "predictions.csv").read_bytes())
            self.assertEqual((resumed / "history.csv").read_bytes(), (uninterrupted / "history.csv").read_bytes())
            load = lambda path: torch.load(path / "resume.pt", map_location="cpu", weights_only=False)
            expected, actual = load(uninterrupted), load(resumed)
            self.assertTrue(manifest_valid(uninterrupted))
            self.assertTrue(manifest_valid(resumed))
            self.assertEqual(actual["epoch"], 2)
            self.assertTrue(actual["indexed_lookahead_state"])
            for name, weights in expected["model_state"].items():
                torch.testing.assert_close(actual["model_state"][name], weights, rtol=0, atol=0)


if __name__ == "__main__":
    _ = unittest.main()
