import argparse
import csv
import json
import os
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, TypedDict, cast

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.splits import load_metadata, make_fold_split
from src.io_utils import sha256, write_json

ESC50_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/meta/esc50.csv"
URBAN_URL = "https://zenodo.org/record/1203745/files/UrbanSound8K.tar.gz"
OVERLAP_FIELDS = [
    "fsID", "urban_clip_count", "urban_classes", "urban_folds", "urban_files",
    "esc50_clip_count", "esc50_categories", "esc50_folds", "esc50_files",
]


class OverlapRow(TypedDict):
    fsID: int
    urban_clip_count: int
    urban_classes: str
    urban_folds: str
    urban_files: str
    esc50_clip_count: int
    esc50_categories: str
    esc50_folds: str
    esc50_files: str


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return [{str(key): str(value) for key, value in row.items()} for row in csv.DictReader(file)]


def run_splits(args: argparse.Namespace) -> None:
    config_path = str(args.config)
    with open(config_path) as file:
        config: dict[str, Any] = yaml.safe_load(file)
    metadata = load_metadata(ROOT / str(config["data_dir"]))
    output_dir = ROOT / str(config["output_dir"]) / "split_audits"
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = cast(dict[str, Any], config["validation"])
    for repeat_index, repeat_raw in enumerate(cast(list[dict[str, Any]], config["repeats"])):
        split_seed = int(repeat_raw.get("split_seed", 0))
        validation_seed = int(repeat_raw["train_seed"]) + int(validation["seed_offset"])
        for fold in cast(list[int], config["folds"]):
            split = make_fold_split(
                metadata=metadata,
                protocol=str(config["protocol"]),
                fold=fold,
                split_seed=split_seed,
                validation_fraction=float(validation["fraction_of_outer_train"]),
                validation_seed=validation_seed,
            )
            destination = output_dir / f"repeat_{repeat_index}_fold_{fold}.json"
            write_json(destination, split.audit)
            print(json.dumps(split.audit))


def download_metadata(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    _ = urllib.request.urlretrieve(ESC50_URL, temporary)
    os.replace(temporary, destination)


def run_esc50(args: argparse.Namespace) -> None:
    urban_path = Path(str(args.urban_metadata))
    esc50_path = Path(str(args.esc50_metadata))
    output_dir = Path(str(args.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    if not esc50_path.exists():
        download_metadata(esc50_path)
    urban = _read_rows(urban_path)
    esc50 = _read_rows(esc50_path)
    if len(urban) != 8732 or len(esc50) != 2000:
        raise ValueError(f"Unexpected metadata sizes: UrbanSound8K={len(urban)}, ESC-50={len(esc50)}")

    esc_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in esc50:
        esc_by_source[str(int(row["src_file"]))].append(row)
    urban_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in urban:
        urban_by_source[str(int(row["fsID"]))].append(row)
    shared = sorted(set(esc_by_source).intersection(urban_by_source), key=int)

    rows: list[OverlapRow] = []
    for source in shared:
        urban_rows = urban_by_source[source]
        esc_rows = esc_by_source[source]
        rows.append(
            {
                "fsID": int(source),
                "urban_clip_count": len(urban_rows),
                "urban_classes": ";".join(sorted({row["class"] for row in urban_rows})),
                "urban_folds": ";".join(sorted({row["fold"] for row in urban_rows}, key=int)),
                "urban_files": ";".join(row["slice_file_name"] for row in urban_rows),
                "esc50_clip_count": len(esc_rows),
                "esc50_categories": ";".join(sorted({row["category"] for row in esc_rows})),
                "esc50_folds": ";".join(sorted({row["fold"] for row in esc_rows}, key=int)),
                "esc50_files": ";".join(row["filename"] for row in esc_rows),
            }
        )

    overlaps_path = output_dir / "overlaps.csv"
    with overlaps_path.with_suffix(".csv.tmp").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OVERLAP_FIELDS)
        writer.writeheader()
        writer.writerows(cast(list[dict[str, Any]], rows))
    os.replace(overlaps_path.with_suffix(".csv.tmp"), overlaps_path)

    overlapping_urban_clips = sum(row["urban_clip_count"] for row in rows)
    audit: dict[str, Any] = {
        "urban_source_url": URBAN_URL,
        "esc50_metadata_url": ESC50_URL,
        "urban_metadata_sha256": sha256(urban_path),
        "esc50_metadata_sha256": sha256(esc50_path),
        "urban_clips": len(urban),
        "esc50_clips": len(esc50),
        "shared_source_recordings": len(shared),
        "urban_clips_with_overlap": overlapping_urban_clips,
        "urban_overlap_fraction": overlapping_urban_clips / len(urban),
        "esc50_clips_with_overlap": sum(row["esc50_clip_count"] for row in rows),
        "expectation_at_least_one_overlap": bool(shared),
    }
    write_json(output_dir / "audit.json", audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    splits = commands.add_parser("splits", allow_abbrev=False)
    _ = splits.add_argument("--config", required=True)
    esc50 = commands.add_parser("esc50", allow_abbrev=False)
    _ = esc50.add_argument("--urban-metadata", default=str(ROOT / "data/UrbanSound8K/metadata/UrbanSound8K.csv"))
    _ = esc50.add_argument("--esc50-metadata", default=str(ROOT / "data/ESC-50/meta/esc50.csv"))
    _ = esc50.add_argument("--output-dir", default=str(ROOT / "artifacts/esc50_audit"))
    args = parser.parse_args()
    command = str(args.command)
    if command == "splits":
        config_path = str(args.config)
        if not Path(config_path).is_file():
            splits.error(f"Config file not found: {config_path}")
        run_splits(args)
    else:
        run_esc50(args)


if __name__ == "__main__":
    main()
