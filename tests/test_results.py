from __future__ import annotations

import ast
import hashlib
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.io_utils import write_json
from src.results import (
    create_release,
    manifest_valid,
    output_lock,
    seal_result,
    verify_release,
)
from src.runner import ROOT, config_fingerprint


class ManifestTests(unittest.TestCase):
    def make_manifest(self, root):
        result = root / "result"
        result.mkdir()
        write_json(result / "run.json", {"complete": True})
        _ = (result / "history.csv").write_text("epoch,loss\n1,0.5\n")
        _ = seal_result(result, {"task": "synthetic"}, "config", ROOT)
        self.assertTrue(manifest_valid(result))
        return result

    def test_manifest_round_trip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            result = self.make_manifest(Path(folder))
            for mutate in (
                lambda: (result / "history.csv").write_text("changed"),
                lambda: (result / "run.json").unlink(),
                lambda: (result / "extra.txt").write_text("unsealed"),
            ):
                with self.subTest(mutate=mutate):
                    _ = mutate()
                    self.assertFalse(manifest_valid(result))
                    _ = (result / "result_manifest.json").unlink(missing_ok=True)
                    for path in (result / "extra.txt",):
                        path.unlink(missing_ok=True)
                    if not (result / "run.json").exists():
                        write_json(result / "run.json", {"complete": True})
                    _ = (result / "history.csv").write_text("epoch,loss\n1,0.5\n")
                    _ = seal_result(result, {"task": "synthetic"}, "config", ROOT)
                    self.assertTrue(manifest_valid(result))

    def test_output_lock_rejects_second_writer(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "result"
            with output_lock(output), self.assertRaisesRegex(RuntimeError, "another process"), output_lock(output):
                pass


class ReleaseTests(unittest.TestCase):
    def make_stage(self, root):
        stage = root / "stage1"
        result = stage / "results/official_corrected/repeat_00/fold_01"
        result.mkdir(parents=True)
        write_json(result / "run.json", {"complete": True})
        _ = (result / "history.csv").write_text("epoch\n1\n")
        _ = seal_result(result, {"task": "synthetic"}, "config", ROOT)
        write_json(stage / "state.json", {
            "config_fingerprint": "config", "smoke_test": True,
            "jobs": {"task": {"status": "completed", "result": "official_corrected/repeat_00/fold_01"}},
        })
        write_json(stage / "manifest.json", {"stage": 1})
        return stage

    def test_release_checksums_cover_every_member(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "releases/stage1_core.zip"
            digest = create_release(self.make_stage(root), archive, "core", 1)
            self.assertEqual(digest, hashlib.sha256(archive.read_bytes()).hexdigest())
            verify_release(archive, digest)
            with zipfile.ZipFile(archive) as payload:
                metadata = json.loads(payload.read("RELEASE.json"))
                checksums = payload.read("SHA256SUMS").decode().splitlines()
                members = {name for name in payload.namelist() if name != "SHA256SUMS"}
            self.assertTrue(metadata["smoke_test"])
            self.assertEqual(len(checksums), len(members))

    def test_release_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "release.zip"
            _ = create_release(self.make_stage(root), archive, "core", 1)
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                verify_release(archive, "0" * 64)

    def test_published_releases_remain_verifiable(self):
        for stage, name in ((1, "stage1_core.zip"), (2, "stage2_transfer_source.zip"), (3, "stage3_transfer_target.zip")):
            with self.subTest(stage=stage):
                metadata = json.loads((ROOT / f"results/stage{stage}/release.json").read_text())
                verify_release(ROOT / "results/releases" / name, metadata["archive_sha256"], allow_missing_checksums=True)


class OrganizationTests(unittest.TestCase):
    def test_runner_has_no_hardcoded_hash_allowlists(self):
        source = (ROOT / "src/runner.py").read_text()
        self.assertEqual(re.findall(r"[0-9a-f]{64}", source), [])
        self.assertNotIn("COMPATIBLE_FINGERPRINTS", source)

    def test_algorithm_layers_do_not_import_orchestration(self):
        for directory in ("data", "training", "experiments", "evaluation"):
            for path in (ROOT / "src" / directory).glob("*.py"):
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        self.assertFalse(any(alias.name == "src.runner" for alias in node.names), path)
                    elif isinstance(node, ast.ImportFrom):
                        self.assertNotEqual(node.module, "src.runner", path)

    def test_no_verbatim_duplicate_top_level_functions(self):
        bodies = {}
        for path in (ROOT / "src").rglob("*.py"):
            for node in ast.parse(path.read_text()).body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    body = ast.dump(ast.Module(body=node.body, type_ignores=[]))
                    self.assertNotIn(body, bodies, f"Duplicate function body: {path}:{node.name} and {bodies.get(body)}")
                    bodies[body] = f"{path}:{node.name}"

    def test_protocol_fingerprints_are_computed_from_configs(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            first = config_fingerprint(run, 1)
            second = config_fingerprint(run, 1)
            self.assertEqual(first, second)
            self.assertNotEqual(first, config_fingerprint(run, 2))


if __name__ == "__main__":
    _ = unittest.main()
