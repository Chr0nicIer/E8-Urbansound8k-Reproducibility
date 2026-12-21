import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.data.splits import make_fold_split
from src.data.transfer_splits import make_source_split
from src.pipeline.coordinator import run_stage
from src.pipeline.core import canonical_jobs
from src.pipeline.storage import archive_directory, sha256
from src.pipeline.transfer import jobs_for_stage, protocol_fingerprint
from src.training.checkpoint import atomic_torch_save, random_states, restore_random_states

ROOT = Path(__file__).resolve().parents[1]


class SplitTests(unittest.TestCase):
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
        control_train, control_validation, _ = make_source_split(
            self.metadata, "random-control", overlap, 0.1, 10042
        )
        self.assertFalse(set(self.metadata.iloc[np.concatenate((train, validation))]["fsID"]) & overlap)
        self.assertEqual((len(train), len(validation)), (len(control_train), len(control_validation)))


class PipelineTests(unittest.TestCase):
    def test_job_keys_are_unique_and_cover_all_stages(self):
        for jobs, count in ((canonical_jobs(), 90), (jobs_for_stage("source"), 9), (jobs_for_stage("target"), 45)):
            self.assertEqual(len(jobs), count)
            self.assertEqual(len({job.key for job in jobs}), count)

    def test_transfer_accepts_the_published_source_protocol(self):
        from src.pipeline.transfer import COMPATIBLE_FINGERPRINTS

        source = json.loads((ROOT / "results/stage2/release.json").read_text())
        current = protocol_fingerprint()
        self.assertIn(source["protocol_fingerprint"], {current, *COMPATIBLE_FINGERPRINTS.get(current, ())})

    def test_coordinator_keeps_worker_ids_on_one_gpu_and_checks_before_aggregation(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snapshot = run / "code"
            snapshot.mkdir()
            (snapshot / "e8.py").write_text(
                "import json, os, sys\n"
                "with open('calls.jsonl', 'a') as log:\n"
                "    print(json.dumps([sys.argv[1:], os.getenv('CUDA_VISIBLE_DEVICES')]), file=log)\n"
            )
            args = SimpleNamespace(
                controlled_python=sys.executable, original_python=sys.executable, session_hours=1
            )
            run_stage("source", run, snapshot, args, ["GPU-test"], 2)
            for worker in range(2):
                calls = run / "workspaces" / f"worker_{worker:02d}" / "calls.jsonl"
                command, gpu = json.loads(calls.read_text())
                self.assertEqual(command[command.index("--worker-id") + 1], str(worker))
                self.assertEqual(command[command.index("--num-workers") + 1], "2")
                self.assertEqual(gpu, "GPU-test")
            calls = run / "workspaces" / "aggregate" / "calls.jsonl"
            check, aggregate = map(json.loads, calls.read_text().splitlines())
            self.assertEqual(check[0][-1], "--check")
            self.assertEqual(aggregate[0][-1], "--aggregate")

    def test_archive_digest_matches_saved_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = root / "fold"
            files.mkdir()
            (files / "run.json").write_text("{}")
            archive = root / "fold.zip"
            self.assertEqual(archive_directory(files, archive), sha256(archive))
            self.assertEqual(sha256(archive), hashlib.sha256(archive.read_bytes()).hexdigest())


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
