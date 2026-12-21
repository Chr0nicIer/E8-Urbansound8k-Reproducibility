import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.pipeline import coordinator, transfer
from src.pipeline.storage import archive_directory


class UnifiedRunTests(unittest.TestCase):
    def test_stage_processes_use_module_entry_point_and_numbered_layout(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snapshot = run / "code"
            worker_module = snapshot / "src/pipeline/worker.py"
            worker_module.parent.mkdir(parents=True)
            for package in (snapshot / "src", worker_module.parent):
                (package / "__init__.py").touch()
            worker_module.write_text(
                "import json, sys\n"
                "with open('calls.jsonl', 'a') as log:\n"
                "    print(json.dumps(sys.argv[1:]), file=log)\n"
            )
            args = SimpleNamespace(
                controlled_python=sys.executable, original_python=sys.executable, session_hours=1
            )
            for stage, label in coordinator.STAGE_NAMES.items():
                with self.subTest(stage=stage):
                    coordinator.run_stage(stage, run, snapshot, args, ["gpu-test"], 1, standard_layout=True)
                    workspace = run / "workspaces" / label
                    worker = json.loads((workspace / "worker_00/calls.jsonl").read_text())
                    check, collect = map(json.loads, (workspace / "aggregate/calls.jsonl").read_text().splitlines())
                    self.assertTrue((run / f"worker-logs/{label}/worker_00.log").is_file())
                    self.assertEqual(check[-1], "--check")
                    if stage == "core":
                        self.assertEqual(worker[0], "core")
                        self.assertIn(str(run / "stage1/workers/worker_00"), worker)
                        self.assertIn(str(run / "stage1/combined"), collect)
                    else:
                        self.assertEqual(worker[0], "transfer-stage")
                        self.assertIn("--standard-layout", worker)
                        self.assertIn("--standard-layout", collect)
                        self.assertEqual(collect[-1], "--aggregate")

    def test_transfer_routes_stage_and_preserves_legacy_layout(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(stage="target", drive_root=root, worker_id=1, num_workers=4,
                                   session_hours=1, standard_layout=True)
            self.assertEqual(transfer.TransferPipeline(args).stage_root, root / "stage3")
            self.assertEqual(transfer.stage_directory(root, "source", True), root / "stage2")
            args.standard_layout = False
            self.assertEqual(transfer.TransferPipeline(args).stage_root, root / "target")

    def test_target_gate_requires_verified_release(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            with self.assertRaisesRegex(RuntimeError, "verified Stage 2 release"):
                coordinator._verify_source_release(run)
            payload = run / "summary"
            payload.mkdir()
            (payload / "run.json").write_text("{}")
            release = run / "releases/stage2_transfer_source.zip"
            digest = archive_directory(payload, release)
            sidecar = release.with_suffix(".zip.sha256")
            sidecar.write_text(f"{digest}  {release.name}\n")
            coordinator._verify_source_release(run)
            sidecar.write_text("bad-checksum")
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                coordinator._verify_source_release(run)

    def test_full_run_orders_stages_and_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            calls = []
            with (
                patch.object(coordinator, "visible_gpus", return_value=[0]),
                patch.object(coordinator, "provision", return_value=run / "code"),
                patch.object(coordinator, "_record_manifest"),
                patch.object(coordinator, "_verify_source_release", side_effect=lambda run: calls.append("check")),
                patch.object(coordinator, "run_stage", side_effect=lambda stage, *args, **kw: calls.append(stage)),
            ):
                coordinator.run_main(["--stage", "all", "--run-root", str(run),
                                      "--original-python", sys.executable])
            self.assertEqual(calls, ["core", "source", "check", "target"])
