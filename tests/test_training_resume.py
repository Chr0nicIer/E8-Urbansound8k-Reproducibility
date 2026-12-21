import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.datasets import MelDataset
from src.data.splits import FoldSplit
from src.pipeline.storage import sync_directory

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
                dataset = MelDataset(pd.DataFrame([row]), np.array([0]), root, source)
                features, label, index = dataset[0]
                torch.testing.assert_close(features, torch.from_numpy(expected.T))
                self.assertEqual((label, index), (3, 0))

    def test_restore_does_not_overwrite_newer_local_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            remote = root / "remote"
            local = root / "local"
            remote.mkdir()
            local.mkdir()
            old = remote / "resume.pt"
            new = local / "resume.pt"
            old.write_text("older")
            new.write_text("newer")
            os.utime(old, (100, 100))
            os.utime(new, (200, 200))
            sync_directory(remote, local, newer_only=True)
            self.assertEqual(new.read_text(), "newer")
            os.utime(old, (300, 300))
            sync_directory(remote, local, newer_only=True)
            self.assertEqual(new.read_text(), "older")
            self.assertEqual(new.stat().st_mtime_ns, old.stat().st_mtime_ns)

    def test_stage1_status_outputs_json(self):
        with tempfile.TemporaryDirectory() as folder:
            output = subprocess.check_output(
                [sys.executable, "e8.py", "pipeline", "--drive-root", folder, "--status"],
                cwd=ROOT, text=True,
            )
            self.assertEqual(json.loads(output)["state"], str(Path(folder) / "state.json"))

    def test_corrected_resume_matches_uninterrupted_training(self):
        from src.experiments import corrected

        class SmallCNN(torch.nn.Module):
            def __init__(self, classes_num):
                super().__init__()
                self.classifier = torch.nn.Linear(4, classes_num)

            def forward(self, inputs, lambdas=None):
                # This test uses odd batches, so Mixup is inactive.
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
            split = FoldSplit(np.arange(3), np.arange(3, 6), np.arange(6, 9), {})
            config = yaml.safe_load((ROOT / "configs/stage1/official_corrected.yaml").read_text())
            config["data_dir"] = "dataset"
            config["training"].update(max_epochs=2, patience=2, batch_size=3, num_workers=0, lookahead_k=1)
            config["mlflow"]["tracking_uri"] = "mlruns"
            config_path = root / "config.yaml"

            def configure(output):
                config["output_dir"] = output
                config_path.write_text(yaml.safe_dump(config))

            save = corrected.atomic_torch_save

            def stop_after_first_epoch(value, path):
                save(value, path)
                if path.name == "resume.pt" and value["epoch"] == 1:
                    raise RuntimeError("simulated interruption")

            with (
                patch.object(corrected, "ROOT", root),
                patch.object(corrected, "load_metadata", return_value=metadata),
                patch.object(corrected, "make_fold_split", return_value=split),
                patch.object(corrected, "Cnn10", SmallCNN),
                patch.object(corrected, "mlflow"),
                patch.object(corrected, "environment_text", return_value="CPU"),
            ):
                configure("uninterrupted")
                uninterrupted = corrected.run(config_path, 0, 1)
                configure("resumed")
                with patch.object(corrected, "atomic_torch_save", side_effect=stop_after_first_epoch):
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        corrected.run(config_path, 0, 1)
                resumed = corrected.run(config_path, 0, 1)

            self.assertEqual((resumed / "predictions.csv").read_bytes(),
                             (uninterrupted / "predictions.csv").read_bytes())
            for name in ("history.csv",):
                self.assertEqual((resumed / name).read_bytes(), (uninterrupted / name).read_bytes())
            load = lambda path: torch.load(path / "resume.pt", map_location="cpu", weights_only=False)
            expected, actual = load(uninterrupted), load(resumed)
            self.assertEqual(actual["epoch"], 2)
            self.assertTrue(actual["indexed_lookahead_state"])
            for name, weights in expected["model_state"].items():
                torch.testing.assert_close(actual["model_state"][name], weights, rtol=0, atol=0)
