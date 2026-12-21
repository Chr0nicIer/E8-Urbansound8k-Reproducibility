import argparse
import csv
import hashlib
import json
import os
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.splits import load_metadata, make_fold_split

ESC50_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def run_splits(args) -> None:
    with open(args.config) as file:
        config = yaml.safe_load(file)
    metadata = load_metadata(ROOT / config["data_dir"])
    output_dir = ROOT / config["output_dir"] / "split_audits"
    output_dir.mkdir(parents=True, exist_ok=True)
    for repeat_index, repeat in enumerate(config["repeats"]):
        split_seed = repeat.get("split_seed", 0)
        validation_seed = repeat["train_seed"] + config["validation"]["seed_offset"]
        for fold in config["folds"]:
            split = make_fold_split(
                metadata=metadata,
                protocol=config["protocol"],
                fold=fold,
                split_seed=split_seed,
                validation_fraction=config["validation"]["fraction_of_outer_train"],
                validation_seed=validation_seed,
            )
            destination = output_dir / f"repeat_{repeat_index}_fold_{fold}.json"
            destination.write_text(json.dumps(split.audit, indent=2) + "\n")
            print(json.dumps(split.audit))


def download_metadata(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    urllib.request.urlretrieve(ESC50_URL, temporary)
    os.replace(temporary, destination)


def run_esc50(args) -> None:
    urban_path = Path(args.urban_metadata)
    esc50_path = Path(args.esc50_metadata)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not esc50_path.exists():
        download_metadata(esc50_path)
    with urban_path.open(newline="") as file:
        urban = list(csv.DictReader(file))
    with esc50_path.open(newline="") as file:
        esc50 = list(csv.DictReader(file))
    if len(urban) != 8732 or len(esc50) != 2000:
        raise ValueError(f"Unexpected metadata sizes: UrbanSound8K={len(urban)}, ESC-50={len(esc50)}")

    esc_by_source = defaultdict(list)
    for row in esc50:
        esc_by_source[str(int(row["src_file"]))].append(row)
    urban_by_source = defaultdict(list)
    for row in urban:
        urban_by_source[str(int(row["fsID"]))].append(row)
    shared = sorted(set(esc_by_source).intersection(urban_by_source), key=int)

    rows = []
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
    fieldnames = list(rows[0]) if rows else ["fsID"]
    with overlaps_path.with_suffix(".csv.tmp").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(overlaps_path.with_suffix(".csv.tmp"), overlaps_path)

    overlapping_urban_clips = sum(row["urban_clip_count"] for row in rows)
    audit = {
        "urban_source_url": "https://zenodo.org/record/1203745/files/UrbanSound8K.tar.gz",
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
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    splits = commands.add_parser("splits")
    splits.add_argument("--config", required=True)
    esc50 = commands.add_parser("esc50")
    esc50.add_argument("--urban-metadata", default=str(ROOT / "data/UrbanSound8K/metadata/UrbanSound8K.csv"))
    esc50.add_argument("--esc50-metadata", default=str(ROOT / "data/ESC-50/meta/esc50.csv"))
    esc50.add_argument("--output-dir", default=str(ROOT / "artifacts/esc50_audit"))
    args = parser.parse_args()
    if args.command == "splits":
        run_splits(args)
    else:
        run_esc50(args)


if __name__ == "__main__":
    main()
