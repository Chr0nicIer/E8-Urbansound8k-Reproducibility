from __future__ import annotations

import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.data import prepare_esc50, prepare_us8k
from src.data.mel import valid_mel


class PreparationTests(unittest.TestCase):
    def test_invalid_mel_is_recomputed_atomically(self):
        cases = (
            (prepare_us8k, SimpleNamespace(fold=1, slice_file_name="broken.wav"), "melTALNet/fold1/broken.npy"),
            (prepare_esc50, SimpleNamespace(filename="broken.wav"), "melTALNet/broken.npy"),
        )
        for module, row, relative in cases:
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                destination = root / relative
                destination.parent.mkdir(parents=True)
                _ = destination.write_bytes(b"broken")
                with patch.object(module, "compute_log_mel", return_value=np.zeros((64, 24), dtype=np.float32)) as compute:
                    _ = module.compute_one_mel(row, root, False)
                compute.assert_called_once()
                self.assertTrue(valid_mel(destination))
                self.assertFalse(list(destination.parent.glob("*.tmp")))

    def test_partial_esc_archive_is_downloaded_again(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            target = root / "data/ESC-50"
            archive = target.parent / f"ESC-50-{prepare_esc50.COMMIT}.tar.gz"
            archive.parent.mkdir(parents=True)
            _ = archive.write_bytes(b"truncated")

            def valid_download(_url, destination):
                with tarfile.open(destination, "w:gz") as output:
                    payload = b"filename,target,fold,category,src_file\n"
                    info = tarfile.TarInfo(f"ESC-50-{prepare_esc50.COMMIT}/meta/esc50.csv")
                    info.size = len(payload)
                    output.addfile(info, io.BytesIO(payload))

            with patch.object(prepare_esc50.urllib.request, "urlretrieve", side_effect=valid_download) as download:
                prepare_esc50.download_dataset(target)
            download.assert_called_once()
            self.assertTrue(prepare_esc50.valid_archive(archive))
            self.assertTrue((target / "meta/esc50.csv").is_file())
            self.assertFalse(archive.with_name(archive.name + ".download").exists())


if __name__ == "__main__":
    _ = unittest.main()
