from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import yaml

from scripts import bootstrap_full_run as bootstrap
from scripts import gpu_smoke
from scripts.colab import make_staged_notebooks as notebooks
from src.io_utils import write_json
from src.results import create_release, seal_result


class BootstrapTests(unittest.TestCase):
    def test_bootstrap_delegates_to_canonical_runner(self):
        args = SimpleNamespace(stage="all", session_hours=8.0)
        command = bootstrap.pipeline_command(args, Path("/controlled"), Path("/original"), Path("/run"))
        self.assertEqual(Path(command[2]).name, "e8.py")
        self.assertEqual(command[command.index("run") + 1:command.index("run") + 3], ["--stage", "all"])
        self.assertIn("--controlled-python", command)

    def test_bootstrap_smoke_command_supports_gpu_count(self):
        args = SimpleNamespace(stage="all", session_hours=8.0, smoke=True, gpus=4)
        command = bootstrap.pipeline_command(args, Path("/controlled"), Path("/original"), Path("/run"))
        self.assertIn("gpu-smoke", command)
        self.assertEqual(command[-2:], ["--gpus", "4"])
        self.assertNotIn("--run-root", command)

    def test_bootstrap_rejects_nonfinite_time(self):
        for value in ("nan", "inf", "0", "-1"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                _ = bootstrap.parser().parse_args(["--session-hours", value])


class NotebookTests(unittest.TestCase):
    def test_notebooks_use_only_shared_runner(self):
        source = cast(str, notebooks.run_cell("core")["source"])
        self.assertIn("e8.py", source)
        self.assertIn("--worker-id", source)
        self.assertIn("--check", source)
        for removed in ("aggregate", "MAX_JOBS", "index %", "src.pipeline"):
            self.assertNotIn(removed, source)
        for stage in ("core", "source", "target"):
            notebook = cast(dict[str, Any], notebooks.make_notebook(stage))
            self.assertEqual(notebook["cells"][-1]["cell_type"], "code")
        quickstart = cast(dict[str, Any], notebooks.make_quickstart())
        self.assertIn("bootstrap", quickstart["cells"][-1]["source"])
        self.assertIn("--smoke", quickstart["cells"][-1]["source"])

    def test_smoke_profile_is_reduced_and_explicit(self):
        with tempfile.TemporaryDirectory() as folder:
            configs = gpu_smoke.prepare_profile(Path(folder))
            for name in ("original_us8k", "official_corrected", "random_corrected"):
                config = yaml.safe_load((configs / "stage1" / f"{name}.yaml").read_text())
                self.assertEqual(config["folds"], [1])
                self.assertEqual(config["training"]["max_epochs"], 1)
            transfer = yaml.safe_load((configs / "transfer_esc50.yaml").read_text())
            self.assertEqual(transfer["variants"], ["full", "clean"])
            self.assertEqual(transfer["training"]["max_epochs"], 3)

    def test_smoke_uses_new_task_adapter(self):
        source = Path(gpu_smoke.__file__).read_text()
        self.assertIn("src.experiment_task", source)
        self.assertNotIn("src.pipeline", source)

    def test_release_comparison_ignores_heartbeat(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            result = root / "stage1/results/task"
            result.mkdir(parents=True)
            write_json(result / "run.json", {"complete": True})
            _ = seal_result(result, {"task": "smoke"}, "config", root)
            archive = root / "releases/stage1_core.zip"
            jobs = {f"task{index}": {"status": "completed", "result": "task", "heartbeat": index} for index in range(3)}
            write_json(root / "stage1/state.json", {"config_fingerprint": "config", "smoke_test": True, "jobs": jobs})
            _ = create_release(root / "stage1", archive, "core", 3)
            first = gpu_smoke.check_release(root, "stage1_core")
            jobs["task0"]["heartbeat"] = 999999
            write_json(root / "stage1/state.json", {"config_fingerprint": "config", "smoke_test": True, "jobs": jobs})
            _ = create_release(root / "stage1", archive, "core", 3)
            self.assertEqual(gpu_smoke.check_release(root, "stage1_core"), first)

    def test_original_python_symlink_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            binary = root / "venv-original/bin"
            binary.mkdir(parents=True)
            python = binary / "python"
            python.symlink_to(sys.executable)
            with patch.object(gpu_smoke, "visible_gpus", return_value=["0"]), patch.object(
                gpu_smoke, "probe"
            ) as probe, patch.object(gpu_smoke, "launch", return_value=(1, False)), self.assertRaisesRegex(
                RuntimeError, "deliberate source interruption"
            ):
                gpu_smoke.main([
                    "--output", str(root / "smoke"), "--original-python", str(python),
                    "--timeout-minutes", "1",
                ])
            self.assertEqual(probe.call_args_list[1].args[0], str(python))


if __name__ == "__main__":
    _ = unittest.main()
