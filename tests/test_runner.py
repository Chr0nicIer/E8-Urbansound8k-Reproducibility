from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src import runner
from src.results import verify_release
from tests.support import (
    make_result,
    prepare_run,
    reduced_configs,
    state,
    synthetic_facts,
)


def synchronous_spawn(args, stage, count, calls=None):
    del count
    instance = runner.StageRunner(runner.options_for(args, stage))

    def execute(task):
        if calls is not None:
            calls.append(task.key)
        make_result(args.run_root.resolve(), task)
        return "success", 0.01

    with patch.object(runner.StageRunner, "execute", side_effect=execute), patch.object(
        runner.StageRunner, "finish_original", return_value=None
    ), patch.object(runner.StageRunner, "preflight", return_value=None), patch.object(
        runner.StageRunner, "write_environment", return_value=None
    ):
        _ = instance.run_worker(runner.filtered(instance.catalog, args))


class CatalogTests(unittest.TestCase):
    def test_full_plan_and_unique_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            for stage, count in ((1, 90), (2, 9), (3, 45)):
                tasks = runner.stage_tasks(run, stage)
                self.assertEqual(len(tasks), count)
                self.assertEqual(len({task.key for task in tasks}), count)
                self.assertTrue(all(task.directory(run).is_relative_to(run) for task in tasks))

    def test_filters_select_the_same_task_objects(self):
        with tempfile.TemporaryDirectory() as folder:
            tasks = runner.stage_tasks(folder, 1)
            args = runner.parser().parse_args(["--kind", "official_corrected", "--repeat", "0", "--fold", "1", "--seeds", "42"])
            selected = runner.filtered(tasks, args)
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0].key, "official_corrected:r0:f01")
            self.assertEqual(runner.filtered(tasks, args)[0].relative_dir, selected[0].relative_dir)

    def test_corrected_identity_uses_actual_split_size(self):
        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 1)
            task = next(task for task in runner.stage_tasks(run, 1) if task.experiment == "official_corrected")
            self.assertEqual(runner.expected_identity(run, task)["test_size"], 2)
            original = next(task for task in runner.stage_tasks(run, 1) if task.experiment == "original_us8k")
            self.assertEqual(runner.expected_identity(run, original)["metadata_sha256"], "urban-metadata")


class WorkerTests(unittest.TestCase):
    def options(self, run, stage):
        return runner.Options(run, stage, sys.executable, sys.executable, worker_id=0, smoke_test=True)

    def test_worker_seals_results_and_releases_stage(self):
        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 1)
            instance = runner.StageRunner(self.options(run, 1))

            def execute(task):
                make_result(run, task)
                return "success", 0.01

            with patch.object(runner.StageRunner, "execute", side_effect=execute), patch.object(
                runner.StageRunner, "finish_original", return_value=None
            ), patch.object(runner.StageRunner, "preflight", return_value=None), patch.object(
                runner.StageRunner, "write_environment", return_value=None
            ):
                summary = instance.run_worker(instance.catalog)
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["executed"], 3)
            self.assertEqual(state(run, 1)["status"], "completed")
            verify_release(runner.release_path(run, 1))
            for task in instance.catalog:
                self.assertTrue(runner.valid_task(run, task))

    def test_resume_skips_verified_results(self):
        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 2)
            instance = runner.StageRunner(self.options(run, 2))
            for task in instance.catalog:
                make_result(run, task)
            with patch.object(runner.StageRunner, "execute") as execute, patch.object(
                runner.StageRunner, "preflight", return_value=None
            ), patch.object(runner.StageRunner, "write_environment", return_value=None):
                summary = instance.run_worker(instance.catalog)
            execute.assert_not_called()
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["executed"], 0)

    def test_corrupt_result_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 1)
            instance = runner.StageRunner(self.options(run, 1))
            task = instance.catalog[0]
            make_result(run, task)
            self.assertTrue(runner.valid_task(run, task))
            _ = (task.directory(run) / "run.json").write_text("{}")
            self.assertFalse(runner.valid_task(run, task))
            self.assertEqual(instance.claim([task]), task)

    def test_failed_task_is_recorded_and_can_be_retried(self):
        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 2)
            instance = runner.StageRunner(self.options(run, 2))
            with patch.object(runner.StageRunner, "execute", return_value=("failed", 0.1)), patch.object(
                runner.StageRunner, "preflight", return_value=None
            ), self.assertRaisesRegex(RuntimeError, "Task failed"):
                _ = instance.run_worker(instance.catalog[:1])
            task = instance.catalog[0]
            self.assertEqual(state(run, 2)["jobs"][task.key]["status"], "failed")
            self.assertEqual(instance.claim([task]), task)

    def test_live_claim_is_not_stolen_and_stale_claim_is_recovered(self):
        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 2)
            instance = runner.StageRunner(self.options(run, 2))
            task = instance.catalog[0]
            started = runner._process_start(os.getpid())
            instance.update(task, {"status": "running", "worker_pid": os.getpid(), "worker_start": started,
                                   "host_id": instance.host_id})
            self.assertIsNone(instance.claim([task]))
            instance.update(task, {"worker_pid": 99999999, "worker_start": 1,
                                   "process_pid": 12345, "process_start": 678})
            with patch("src.runner._pid_alive", side_effect=(False, True)), patch("src.runner._kill_group") as kill:
                self.assertEqual(instance.claim([task]), task)
            kill.assert_called_once_with(12345)

    def test_remote_claim_uses_heartbeat_and_never_kills_local_pid(self):
        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 2)
            instance = runner.StageRunner(self.options(run, 2))
            task = instance.catalog[0]
            started = runner._process_start(os.getpid())
            instance.update(task, {
                "status": "running", "host_id": "another-host", "worker_pid": os.getpid(),
                "worker_start": started, "process_pid": os.getpid(), "process_start": started,
                "heartbeat": runner.time.time(),
            })
            self.assertIsNone(instance.claim([task]))
            instance.update(task, {"heartbeat": 0})
            with patch("src.runner._kill_group") as kill:
                self.assertEqual(instance.claim([task]), task)
            kill.assert_not_called()
            record = instance.load_state()["jobs"][task.key]
            self.assertEqual(record["host_id"], instance.host_id)
            self.assertEqual(record["claim_id"], instance.claim_id)
            instance.update(task, {"claim_id": "previous-owner"})
            with self.assertRaisesRegex(RuntimeError, "Task lease lost"):
                instance.update(task, {}, owned=True)

    def test_changed_config_requires_new_run_root(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = prepare_run(root, 1)
            config = root / "configs/stage1/original_us8k.yaml"
            _ = config.write_text(config.read_text().replace("- 42", "- 43", 1))
            with self.assertRaisesRegex(RuntimeError, "config changed|manifest mismatch|Resolved config"):
                runner.materialize_configs(run, 1, root / "configs")


class CoordinatorTests(unittest.TestCase):
    def invoke(self, directory, stages):
        configs = reduced_configs(directory)
        calls = []
        with synthetic_facts(), patch("src.runner.visible_gpus", return_value=["0"]), patch(
            "src.runner.StageRunner.preflight", return_value=None
        ), patch("src.runner.StageRunner.write_environment", return_value=None), patch(
            "src.runner.spawn_workers",
            side_effect=lambda args, stage, count: synchronous_spawn(args, stage, count, calls),
        ):
            for stage in stages:
                runner.main([
                    "--stage", str(stage), "--run-root", str(directory / "run"),
                    "--configs-root", str(configs), "--original-python", sys.executable,
                    "--controlled-python", sys.executable, "--smoke-test",
                ])
        return calls

    def test_full_and_staged_runs_use_one_engine(self):
        for stages in (("all",), (1, 2, 3)):
            with self.subTest(stages=stages), tempfile.TemporaryDirectory() as folder:
                calls = self.invoke(Path(folder), stages)
                self.assertEqual(len(calls), 7)
                self.assertEqual(len(set(calls)), 7)
                for stage, count in ((1, 3), (2, 2), (3, 2)):
                    self.assertEqual(state(Path(folder) / "run", stage)["status"], "completed")
                    self.assertEqual(len(state(Path(folder) / "run", stage)["jobs"]), count)
                    verify_release(runner.release_path(Path(folder) / "run", stage))

    def test_second_full_run_does_not_retrain(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(len(self.invoke(root, ("all",))), 7)
            self.assertEqual(self.invoke(root, ("all",)), [])

    def test_status_and_dry_run_do_not_train(self):
        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 1)
            outputs = {}
            for args in (["--status"], ["--dry-run"]):
                output = io.StringIO()
                with patch("src.runner.StageRunner.execute") as execute, redirect_stdout(output):
                    runner.main(["--stage", "1", "--run-root", str(run), *args])
                execute.assert_not_called()
                outputs[args[0]] = output.getvalue()
            self.assertEqual(json.loads(outputs["--status"])["planned"], 3)
            self.assertIn("pending", outputs["--dry-run"])

    def test_invalid_cli_values_are_rejected(self):
        invalid = (
            ["--session-hours", "nan"], ["--session-hours", "inf"], ["--repeat", "-1"],
            ["--fold", "0"], ["--num-workers", "0"], ["--worker-id", "0"],
            ["--status", "--dry-run"], ["--max-jobs", "1"], ["--unknown"],
        )
        for arguments in invalid:
            with self.subTest(arguments=arguments), self.assertRaises(SystemExit) as caught:
                runner.main(arguments)
            self.assertEqual(caught.exception.code, 2)

    def test_old_public_commands_are_gone(self):
        for command in ("original", "original-all", "corrected", "transfer", "pipeline", "aggregate", "coordinate"):
            with self.subTest(command=command):
                result = subprocess.run([sys.executable, "e8.py", command], cwd=runner.ROOT,
                                        capture_output=True, check=False)
                self.assertEqual(result.returncode, 2)


class AdvancedRunnerTests(unittest.TestCase):
    def test_real_subprocess_success_failure_and_deadline(self):
        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 2)
            instance = runner.StageRunner(runner.Options(
                run, 2, sys.executable, sys.executable, smoke_test=True,
            ))
            task = instance.catalog[0]
            for code, expected in (("print('subprocess-ok')", "success"), ("raise SystemExit(3)", "failed")):
                instance.update(task, {"status": "failed"})
                self.assertEqual(instance.claim([task]), task)
                with self.subTest(expected=expected), patch.object(
                    instance, "command", return_value=([sys.executable, "-c", code], runner.ROOT)
                ):
                    status, _ = instance.execute(task)
                self.assertEqual(status, expected)
            self.assertIn("subprocess-ok", (task.directory(run) / "output.log").read_text())
            limited = runner.StageRunner(runner.Options(
                run, 2, sys.executable, sys.executable, session_hours=1e-9, smoke_test=True,
            ))
            limited.update(task, {"status": "failed"})
            self.assertEqual(limited.claim([task]), task)
            with patch.object(limited, "command", return_value=([sys.executable, "-c", "import time; time.sleep(30)"], runner.ROOT)):
                status, _ = limited.execute(task)
            self.assertEqual(status, "session_limit")

    def test_spawn_forwards_filters_and_assigns_each_gpu(self):
        with tempfile.TemporaryDirectory() as folder:
            args = runner.parser().parse_args([
                "--run-root", folder, "--stage", "1", "--kind", "official_corrected",
                "--repeat", "0", "--fold", "1", "--num-workers", "2",
                "--controlled-python", sys.executable, "--original-python", sys.executable,
            ])
            commands, environments = [], []

            class FinishedProcess:
                def __init__(self, pid):
                    self.pid = pid
                    self.returncode = 0

                def poll(self):
                    return 0

            def popen(command, **kwargs):
                commands.append(command)
                environments.append(kwargs["env"])
                return FinishedProcess(1000 + len(commands))

            with patch("src.runner.visible_gpus", return_value=["3", "5"]), patch(
                "src.runner.subprocess.Popen", side_effect=popen
            ):
                runner.spawn_workers(args, 1, 2)
            self.assertEqual(len(commands), 2)
            self.assertEqual([env["CUDA_VISIBLE_DEVICES"] for env in environments], ["3", "5"])
            for command in commands:
                for option in ("--kind", "--repeat", "--fold", "--worker-id"):
                    self.assertIn(option, command)

    def test_kind_infers_stage_for_inspection(self):
        with tempfile.TemporaryDirectory() as folder:
            output = io.StringIO()
            with redirect_stdout(output):
                runner.main(["--kind", "source", "--dry-run", "--run-root", folder])
            self.assertEqual(len(output.getvalue().splitlines()), 9)
            self.assertIn("stage=2", output.getvalue())
            self.assertNotIn("stage=1", output.getvalue())

    def test_two_workers_never_execute_the_same_task(self):
        from concurrent.futures import ThreadPoolExecutor

        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 1)
            calls = []

            def execute(task):
                calls.append(task.key)
                make_result(run, task)
                return "success", 0.01

            def work(worker_id):
                instance = runner.StageRunner(runner.Options(
                    run, 1, sys.executable, sys.executable, worker_id=worker_id, smoke_test=True,
                ))
                return instance.run_worker(instance.catalog)

            with patch.object(runner.StageRunner, "execute", side_effect=execute), patch.object(
                runner.StageRunner, "finish_original", return_value=None
            ), patch.object(runner.StageRunner, "preflight", return_value=None), patch.object(
                runner.StageRunner, "write_environment", return_value=None
            ), ThreadPoolExecutor(max_workers=2) as pool:
                summaries = list(pool.map(work, (0, 1)))
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(set(calls)), 3)
            self.assertTrue(all(summary["stage_completed"] for summary in summaries))
            self.assertEqual(state(run, 1)["status"], "completed")

    def test_commands_use_canonical_configs_and_original_cwd(self):
        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 1)
            instance = runner.StageRunner(runner.Options(
                run, 1, sys.executable, sys.executable, smoke_test=True,
            ))
            original = next(task for task in instance.catalog if task.experiment == "original_us8k")
            command, cwd = instance.command(original)
            self.assertEqual(command[0], sys.executable)
            self.assertTrue(command[1].endswith("scripts/original/run_fold.py"))
            self.assertEqual((cwd / "../data/UrbanSound8K").resolve(), runner.ROOT / "data/UrbanSound8K")
            for option in ("--seed", "--fold", "--batch_size", "--init_lr", "--alpha", "--max_epochs"):
                self.assertIn(option, command)
            corrected = next(task for task in instance.catalog if task.experiment == "official_corrected")
            command, cwd = instance.command(corrected)
            self.assertEqual(cwd, runner.ROOT)
            self.assertEqual(command[1:3], ["-m", "src.experiment_task"])
            self.assertIn(str(run / "stage1/configs/official_corrected.yaml"), command)

    def test_smoke_flag_is_restored_from_state(self):
        with tempfile.TemporaryDirectory() as folder:
            run = prepare_run(Path(folder), 2)
            first = runner.StageRunner(runner.Options(run, 2, sys.executable, sys.executable, smoke_test=True))
            self.assertTrue(first.smoke_test)
            second = runner.StageRunner(runner.Options(run, 2, sys.executable, sys.executable))
            self.assertTrue(second.smoke_test)

    def test_finalize_restores_original_report_and_checks_sidecar(self):
        with tempfile.TemporaryDirectory() as folder, synthetic_facts():
            run = prepare_run(Path(folder), 1)
            instance = runner.StageRunner(runner.Options(
                run, 1, sys.executable, sys.executable, smoke_test=True,
            ))
            for task in instance.catalog:
                make_result(run, task)
            with patch.object(runner.StageRunner, "write_environment", return_value=None):
                _ = instance.finalize()
                report = run / "stage1/results/original_us8k/seed_42/report.txt"
                report.unlink()
                _ = instance.finalize()
                self.assertTrue(report.is_file())
            sidecar = runner.release_path(run, 1).with_suffix(".zip.sha256")
            _ = sidecar.write_text("0" * 64 + "  stage1_core.zip\n")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                _ = runner.verify_stage_release(run, 1)


if __name__ == "__main__":
    _ = unittest.main()
