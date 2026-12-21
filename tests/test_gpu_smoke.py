import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from src.pipeline import smoke


class GpuSmokeTests(unittest.TestCase):
    def test_profile_is_small_and_isolated(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkout = Path(temporary) / "checkout-without-data"
            checkout.mkdir()
            (checkout / "e8.py").symlink_to(smoke.ROOT / "e8.py")
            (checkout / "original").symlink_to(smoke.ROOT / "original", target_is_directory=True)
            with patch("src.pipeline.coordinator.ROOT", checkout):
                project = smoke.prepare_profile(Path(temporary) / "profile")
            configs = project / "configs"
            self.assertTrue((configs / "gpu-smoke.yaml").is_file())
            self.assertEqual(list((project / "data").iterdir()), [])
            self.assertFalse((smoke.ROOT / "configs/gpu-smoke.yaml").exists())
            original = yaml.safe_load((configs / "stage1/original_us8k.yaml").read_text())
            self.assertEqual(original["folds"], [1])
            self.assertEqual(original["training"]["max_epochs"], 1)
            transfer = yaml.safe_load((configs / "transfer_esc50.yaml").read_text())
            self.assertEqual(transfer["variants"], ["full", "clean"])
            self.assertEqual(transfer["folds"], [1])
            self.assertEqual(len(transfer["repeats"]), 1)

    @unittest.skipUnless(sys.platform.startswith("linux"), "uses Linux process state")
    def test_interruption_waits_for_checkpoint_and_kills_training_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = root / "src/pipeline/worker.py"
            worker.parent.mkdir(parents=True)
            (root / "src/__init__.py").touch()
            (worker.parent / "__init__.py").touch()
            worker.write_text("from time import sleep\nfrom pathlib import Path\n"
                              "Path('resume.pt').touch()\nsleep(30)\n")
            middle = (
                "import subprocess, sys; "
                "p = subprocess.Popen([sys.executable, '-m', 'src.pipeline.worker', "
                "'transfer', 'source', '--config', 'test'], start_new_session=True); "
                "sys.exit(7 if p.wait() < 0 else 8)"
            )
            coordinator = subprocess.Popen(
                [sys.executable, "-c",
                 f"import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-c', {middle!r}]))"],
                cwd=root,
            )
            checkpoint = root / "resume.pt"
            try:
                self.assertFalse(smoke.interrupt_source(coordinator.pid, root, root / "missing.pt"))
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if smoke.interrupt_source(coordinator.pid, root, checkpoint):
                        break
                    time.sleep(0.05)
                else:
                    self.fail("The test training process was not interrupted")
                self.assertEqual(coordinator.wait(timeout=5), 7)
            finally:
                if coordinator.poll() is None:
                    smoke.interrupt_source(coordinator.pid, root, checkpoint)
                    coordinator.terminate()
                    coordinator.wait(timeout=5)
