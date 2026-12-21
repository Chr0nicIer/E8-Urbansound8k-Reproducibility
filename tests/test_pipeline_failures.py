import json
import os
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.pipeline import aggregate, core, transfer
from src.pipeline.coordinator import run_stage
from src.pipeline.process import run_training_process
from src.pipeline.storage import archive_directory, restore_archive, write_json


class WorkerProcessTests(unittest.TestCase):
    def test_process_status_and_log_mode(self):
        for pipeline_class in (core.Pipeline, transfer.TransferPipeline):
            for exit_code in (0, 7):
                with self.subTest(pipeline=pipeline_class.__name__, exit_code=exit_code):
                    status = self.run_worker(
                        pipeline_class, f"print('worker output'); raise SystemExit({exit_code})"
                    )
                    self.assertEqual(status, "success" if exit_code == 0 else "failed")

    def test_deadline_stops_child_before_it_finishes(self):
        for pipeline_class in (core.Pipeline, transfer.TransferPipeline):
            with self.subTest(pipeline=pipeline_class.__name__):
                status = self.run_worker(
                    pipeline_class,
                    "print('worker output', flush=True); import time; time.sleep(20); "
                    "from pathlib import Path; Path('late.txt').touch()",
                    timeout=1,
                )
                self.assertEqual(status, "session_limit")

    @unittest.skipUnless(sys.platform.startswith("linux"), "uses Linux process state")
    def test_deadline_also_stops_descendant_that_ignores_sigterm(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            child = (
                "import os, signal, time; from pathlib import Path; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "Path('child.pid').write_text(str(os.getpid())); time.sleep(20)"
            )
            script = (
                "import subprocess, sys; "
                "subprocess.Popen([sys.executable, '-c', sys.argv[1]]).wait()"
            )
            result = run_training_process(
                [sys.executable, "-c", script, child],
                cwd=root,
                log_path=root / "output.log",
                append_log=False,
                seed=42,
                deadline=time.monotonic() + 2,
                sync_seconds=0.1,
                sync_outputs=lambda: None,
            )
            self.assertEqual(result.status, "session_limit")
            pid = int((root / "child.pid").read_text())
            proc = Path(f"/proc/{pid}/stat")
            limit = time.monotonic() + 2
            while time.monotonic() < limit:
                try:
                    state = proc.read_text().rsplit(")", 1)[1].split()[0]
                except FileNotFoundError:
                    break
                if state in {"Z", "X"}:
                    break
                time.sleep(0.02)
            else:
                # Avoid leaving a live subprocess if the group cleanup regresses.
                try:
                    os.kill(pid, 9)
                except ProcessLookupError:
                    pass
                self.fail("Descendant survived the worker deadline")

    def run_worker(self, pipeline_class, script, timeout=5):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            local = root / "local"
            local.mkdir()
            log = local / "output.log"
            log.write_text("previous attempt\n")
            job = SimpleNamespace(key="job", local_dir=local, relative_dir=Path("fold"),
                                  kind="corrected", seed=42)
            pipeline = pipeline_class.__new__(pipeline_class)
            pipeline.args = SimpleNamespace(sync_seconds=0.05)
            pipeline.results = root / "results"
            pipeline.state = {"jobs": {"job": {}}}
            pipeline.stopped_by_deadline = False
            pipeline.deadline = time.monotonic() + timeout
            command = [sys.executable, "-c", script]
            if pipeline_class is core.Pipeline:
                pipeline.command = lambda job: (command, root)
                status = pipeline.run_process(job)
            else:
                pipeline.command = lambda job: command
                with patch.object(transfer, "ROOT", root):
                    status = pipeline.run_process(job)
            self.assertEqual(pipeline.stopped_by_deadline, status == "session_limit")
            self.assertIn("runtime_seconds", pipeline.state["jobs"]["job"])
            text = log.read_text()
            self.assertIn("\nworker output\n", text)
            self.assertEqual("previous attempt" in text, pipeline_class is transfer.TransferPipeline)
            self.assertEqual((pipeline.results / "fold/output.log").read_text(), text)
            self.assertFalse((root / "late.txt").exists())
            return status


class AggregationFailureTests(unittest.TestCase):
    def test_invalid_worker_archive_blocks_aggregation(self):
        for stage in ("core", "source"):
            for problem in ("missing", "checksum"):
                with self.subTest(stage=stage, problem=problem), tempfile.TemporaryDirectory() as folder:
                    root = Path(folder)
                    is_core = stage == "core"
                    workers = root / stage / "workers"
                    worker = workers / "worker_00"
                    job = core.canonical_jobs()[0] if is_core else transfer.jobs_for_stage(stage)[0]
                    result = worker / "results" / job.relative_dir
                    result.mkdir(parents=True)
                    (result / "run.json").write_text("{}")
                    archive = worker / "archives" / job.relative_dir.with_suffix(".zip")
                    checksum = archive_directory(result, archive)
                    if problem == "missing":
                        archive.unlink()
                    else:
                        with archive.open("ab") as file:
                            file.write(b"changed")
                    write_json(worker / "state.json", {
                        "worker_id": 0, "num_workers": 1,
                        "protocol_fingerprint": (
                            core.protocol_fingerprint() if is_core else transfer.protocol_fingerprint()
                        ),
                        "jobs": {job.key: {"status": "completed", "sha256": checksum}},
                    })
                    error = "Missing" if problem == "missing" else "SHA-256 mismatch"
                    if is_core:
                        with patch.object(aggregate, "canonical_jobs", return_value=[job]):
                            with self.assertRaisesRegex(RuntimeError, error):
                                aggregate.validate_workers(workers, 1)
                    else:
                        with patch.object(transfer, "jobs_for_stage", return_value=[job]):
                            with self.assertRaisesRegex(RuntimeError, error):
                                aggregate.aggregate_transfer(SimpleNamespace(stage=stage, drive_root=root, num_workers=1))
                    self.assertFalse((root / stage / "combined").exists())

    def test_coordinator_does_not_aggregate_after_worker_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            snapshot = run / "code"
            snapshot.mkdir()
            (snapshot / "e8.py").write_text("raise SystemExit(7)\n")
            args = SimpleNamespace(
                controlled_python=sys.executable, original_python=sys.executable, session_hours=1
            )
            with self.assertRaisesRegex(RuntimeError, "Failed workers"):
                run_stage("source", run, snapshot, args, ["GPU-test"], 1)
            self.assertFalse((run / "workspaces/aggregate").exists())


class ArchiveRestoreTests(unittest.TestCase):
    def test_failed_restore_preserves_local_result(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            destination = root / "fold"
            destination.mkdir()
            (destination / "run.json").write_text("existing result")
            archive = root / "fold.zip"
            with zipfile.ZipFile(archive, "w") as file:
                file.writestr("another-fold/run.json", "unexpected result")
            with self.assertRaisesRegex(RuntimeError, "Unexpected archive member"):
                restore_archive(archive, destination)
            self.assertEqual((destination / "run.json").read_text(), "existing result")
            self.assertFalse((root / "another-fold").exists())
            self.assertEqual(list(root.glob(".restore-*")), [])

class ResumeTests(unittest.TestCase):
    def test_transfer_retries_failed_job_and_keeps_verified_job(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            drive = root / "drive"
            jobs = transfer.jobs_for_stage("source")[:2]
            args = SimpleNamespace(
                stage="source", drive_root=drive, worker_id=0, num_workers=1,
                session_hours=1, status=False, dry_run=False, max_jobs=None, sync_seconds=1,
            )
            attempts = []

            def run_process(pipeline, job):
                attempts.append(job.key)
                job.local_dir.mkdir(parents=True, exist_ok=True)
                saved = pipeline.results / job.relative_dir / "resume.pt"
                if job == jobs[1] and not saved.exists():
                    saved.parent.mkdir(parents=True)
                    saved.write_text("checkpoint")
                    return "failed"
                if job == jobs[1]:
                    self.assertEqual((job.local_dir / "resume.pt").read_text(), "checkpoint")
                manifest = {"variant": job.variant, "train_seed": job.seed}
                write_json(job.local_dir / "source_manifest.json", manifest)
                write_json(job.local_dir / "run.json", {**manifest, "stage": "source", "complete": True})
                (job.local_dir / "best.pt").write_bytes(b"synthetic weights")
                (job.local_dir / "history.csv").touch()
                return "success"

            with (
                patch.object(transfer, "ARTIFACTS", root / "local"),
                patch.object(transfer, "jobs_for_stage", return_value=jobs),
                patch.object(transfer.TransferPipeline, "save_environment"),
                patch.object(transfer.TransferPipeline, "preflight"),
                patch.object(transfer.TransferPipeline, "run_process", run_process),
            ):
                first = transfer.TransferPipeline(args)
                with self.assertRaisesRegex(RuntimeError, "Job failed"):
                    first.run()
                self.assertEqual(json.loads(first.state_path.read_text())["status"], "failed")
                self.assertTrue(first.archive_valid(jobs[0]))
                retry = transfer.TransferPipeline(args)
                retry.run()
                self.assertEqual(retry.state["status"], "completed")
                self.assertEqual(attempts, [jobs[0].key, jobs[1].key, jobs[1].key])
                self.assertEqual(set(aggregate.validate_transfer_workers("source", drive, 1)[1]),
                                 {job.key for job in jobs})
