"""Rebuild and byte-compare all published tables from the three release archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.core import evaluate
from src.evaluation.transfer import evaluate_source, evaluate_target

ARCHIVES = {1: "stage1_core.zip", 2: "stage2_transfer_source.zip", 3: "stage3_transfer_target.zip"}


def rebuild(destination: Path | None = None) -> int:
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        for stage, name in ARCHIVES.items():
            archive = ROOT / "results/releases" / name
            expected = json.loads((ROOT / f"results/stage{stage}/release.json").read_text())
            with archive.open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == expected["archive_sha256"]
            with ZipFile(archive) as release:
                release.extractall(scratch / f"stage{stage}")
        _ = shutil.copytree(ROOT / "configs/stage1", scratch / "configs/stage1")
        (scratch / "artifacts").symlink_to(scratch / "stage1/results", target_is_directory=True)
        config = yaml.safe_load((ROOT / "configs/transfer_esc50.yaml").read_text())
        config["source_output_dir"] = str(scratch / "stage2/results/transfer_source")
        config["target_output_dir"] = str(scratch / "stage3/results/transfer_target")
        _ = (scratch / "configs/transfer_esc50.yaml").write_text(yaml.safe_dump(config))
        evaluate(
            [scratch / "configs/stage1/official_corrected.yaml", scratch / "configs/stage1/random_corrected.yaml"],
            scratch / "stage1/results/original_us8k", scratch / "rebuilt-stage1", project_root=scratch,
        )
        evaluate_source(scratch / "configs/transfer_esc50.yaml", scratch / "rebuilt-stage2")
        evaluate_target(scratch / "configs/transfer_esc50.yaml", scratch / "rebuilt-stage3")
        compared = 0
        for stage in (1, 2, 3):
            rebuilt = scratch / f"rebuilt-stage{stage}"
            for path in rebuilt.iterdir():
                if path.read_bytes() != (ROOT / f"results/stage{stage}" / path.name).read_bytes():
                    raise RuntimeError(f"Published table differs: {path}")
                compared += 1
            if destination is not None:
                _ = shutil.copytree(rebuilt, destination / f"stage{stage}", dirs_exist_ok=True)
        return compared


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    _ = parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    compared = rebuild(args.output_dir)
    print(f"Verified {compared} published tables: byte-identical")


if __name__ == "__main__":
    main()
