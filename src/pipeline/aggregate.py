import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from src.pipeline import transfer
from src.pipeline.core import (
    EXPERIMENTS,
    Pipeline,
    canonical_jobs,
    protocol_fingerprint,
    protocol_fingerprints,
)

from src.pipeline.release import create_release
from src.pipeline.storage import archive_directory, atomic_copy, sync_directory, utc_now, verify_archive, write_json


class IncompleteWorkers(RuntimeError):
    pass


def smoke_summary(combined, stage, jobs):
    write_json(combined / "results/summary/gpu_smoke.json", {
        "smoke_test": True,
        "stage": stage,
        "verified_jobs": [job.key for job in jobs],
    })


def validate_workers(workers_root: Path, num_workers: int):
    jobs = canonical_jobs()
    expected = {
        worker_id: [job for index, job in enumerate(jobs) if index % num_workers == worker_id]
        for worker_id in range(num_workers)
    }
    fingerprints = protocol_fingerprints()
    validated = {}
    missing = []
    states = {}

    for worker_id in range(num_workers):
        root = workers_root / f"worker_{worker_id:02d}"
        state_path = root / "state.json"
        if not state_path.exists():
            missing.extend(job.key for job in expected[worker_id])
            continue
        state = json.loads(state_path.read_text())
        states[worker_id] = state
        if state.get("protocol_fingerprint") not in fingerprints:
            raise RuntimeError(f"Protocol fingerprint mismatch in {state_path}")
        if (state.get("worker_id"), state.get("num_workers")) != (worker_id, num_workers):
            raise RuntimeError(f"Worker identity mismatch in {state_path}")

        owned_keys = {job.key for job in expected[worker_id]}
        for key, record in state.get("jobs", {}).items():
            if key in owned_keys or record.get("status") != "completed":
                continue
            if any(key == job.key for job in jobs):
                raise RuntimeError(f"Completed job {key} is assigned to another worker in {state_path}")

        for job in expected[worker_id]:
            record = state.get("jobs", {}).get(job.key, {})
            archive = root / "archives" / job.relative_dir.with_suffix(".zip")
            result = root / "results" / job.relative_dir
            if record.get("status") != "completed" or not archive.exists() or not result.is_dir():
                missing.append(job.key)
                continue
            verify_archive(archive, record.get("sha256"))
            validated[job.key] = (job, root, record)

    if missing:
        raise IncompleteWorkers(f"Missing {len(missing)} of {len(jobs)} jobs: {', '.join(missing)}")
    return jobs, validated, states


def merge_workers(workers_root: Path, combined: Path, num_workers: int, jobs, validated, states) -> None:
    merged_records = {}
    for job in jobs:
        _, root, record = validated[job.key]
        worker_id = record.get("worker_id", root.name)
        sync_directory(root / "results" / job.relative_dir, combined / "results" / job.relative_dir)
        atomic_copy(
            root / "archives" / job.relative_dir.with_suffix(".zip"),
            combined / "archives" / job.relative_dir.with_suffix(".zip"),
        )
        merged_record = dict(record)
        merged_record["source_worker"] = str(worker_id)
        merged_records[job.key] = merged_record

    for worker_id in range(num_workers):
        root = workers_root / f"worker_{worker_id:02d}"
        provenance = combined / "provenance" / f"worker_{worker_id:02d}"
        if (root / "manifest.json").exists():
            atomic_copy(root / "manifest.json", provenance / "manifest.json")
        sync_directory(root / "environment", provenance / "environment")

    for experiment in EXPERIMENTS:
        source = workers_root / "worker_00/results" / experiment / "split_audits"
        sync_directory(source, combined / "results" / experiment / "split_audits")

    fingerprint = protocol_fingerprint()
    write_json(combined / "state.json", {
        "version": 1,
        "protocol_fingerprint": fingerprint,
        "worker_id": 0,
        "num_workers": 1,
        "created_utc": utc_now(),
        "status": "completed",
        "aggregated_from": num_workers,
        "jobs": merged_records,
    })
    write_json(combined / "manifest.json", {
        "created_utc": utc_now(),
        "protocol_fingerprint": fingerprint,
        "worker_id": 0,
        "num_workers": 1,
        "aggregated_from": num_workers,
        "resume_unit": "completed fold",
        "mid_epoch_resume": False,
    })


def validate_transfer_workers(stage, drive, num_workers, *, standard_layout=False):
    workers = transfer.stage_directory(drive, stage, standard_layout) / "workers"
    jobs = transfer.jobs_for_stage(stage)
    fingerprint = transfer.protocol_fingerprint()
    valid_fingerprints = {fingerprint, *transfer.COMPATIBLE_FINGERPRINTS.get(fingerprint, ())}
    expected = {
        worker_id: [job for index, job in enumerate(jobs) if index % num_workers == worker_id]
        for worker_id in range(num_workers)
    }
    validated = {}
    states = {}
    missing = []
    for worker_id in range(num_workers):
        root = workers / f"worker_{worker_id:02d}"
        state_path = root / "state.json"
        if not state_path.exists():
            missing.extend(job.key for job in expected[worker_id])
            continue
        state = json.loads(state_path.read_text())
        states[worker_id] = state
        if state.get("protocol_fingerprint") not in valid_fingerprints:
            raise RuntimeError(f"Fingerprint mismatch: {state_path}")
        if (state.get("worker_id"), state.get("num_workers")) != (worker_id, num_workers):
            raise RuntimeError(f"Worker identity mismatch: {state_path}")
        for job in expected[worker_id]:
            record = state.get("jobs", {}).get(job.key, {})
            archive = root / "archives" / job.relative_dir.with_suffix(".zip")
            result = root / "results" / job.relative_dir
            if record.get("status") != "completed" or not archive.exists() or not result.is_dir():
                missing.append(job.key)
                continue
            verify_archive(archive, record.get("sha256"))
            validated[job.key] = (job, root, record)
    if missing:
        raise RuntimeError(f"Missing {len(missing)} of {len(jobs)} {stage} jobs")
    return jobs, validated, states


def aggregate_transfer(args):
    drive = Path(args.drive_root)
    standard_layout = getattr(args, "standard_layout", False)
    stage_dir = transfer.stage_directory(drive, args.stage, standard_layout)
    combined = stage_dir / "combined"
    jobs, validated, states = validate_transfer_workers(
        args.stage, drive, args.num_workers, standard_layout=standard_layout
    )
    records = {}
    for job in jobs:
        _, root, record = validated[job.key]
        sync_directory(root / "results" / job.relative_dir, combined / "results" / job.relative_dir)
        atomic_copy(
            root / "archives" / job.relative_dir.with_suffix(".zip"),
            combined / "archives" / job.relative_dir.with_suffix(".zip"),
        )
        merged = dict(record)
        merged["source_worker"] = root.name
        records[job.key] = merged
    for worker_id in states:
        root = stage_dir / "workers" / f"worker_{worker_id:02d}"
        provenance = combined / "provenance" / f"worker_{worker_id:02d}"
        if (root / "manifest.json").exists():
            atomic_copy(root / "manifest.json", provenance / "manifest.json")
        sync_directory(root / "environment", provenance / "environment")
    write_json(combined / "state.json", {
        "version": 1,
        "stage": args.stage,
        "protocol_fingerprint": transfer.protocol_fingerprint(),
        "worker_id": 0,
        "num_workers": 1,
        "created_utc": utc_now(),
        "status": "completed",
        "aggregated_from": args.num_workers,
        "jobs": records,
    })
    write_json(combined / "manifest.json", {
        "stage": args.stage,
        "protocol_fingerprint": transfer.protocol_fingerprint(),
        "aggregated_from": args.num_workers,
        "resume_unit": "completed epoch for transfer; completed job archive",
    })
    restore_args = argparse.Namespace(
        stage=args.stage,
        drive_root=args.drive_root,
        standard_layout=standard_layout,
        worker_id=0,
        num_workers=args.num_workers,
        controlled_python=args.controlled_python,
        session_hours=11,
        sync_seconds=60,
        max_jobs=None,
    )
    pipeline = transfer.TransferPipeline(restore_args)
    pipeline.state = json.loads((combined / "state.json").read_text())
    pipeline.state_path = combined / "state.json"
    pipeline.results = combined / "results"
    pipeline.archives = combined / "archives"
    pipeline.worker_root = combined
    for job in jobs:
        pipeline.restore(job)
        if not pipeline.local_valid(job):
            raise RuntimeError(f"Archived result failed validation: {job.key}")
    summary = transfer.ARTIFACTS / f"transfer_summary_{args.stage}"
    smoke = (transfer.ROOT / "configs/gpu-smoke.yaml").is_file()
    if not smoke or args.stage == "source":
        subprocess.run(
            [
                os.path.abspath(args.controlled_python),
                "-m", "src.pipeline.worker", "evaluate-transfer",
                args.stage,
                "--config", str(transfer.CONFIG),
                "--output-dir", str(summary),
            ],
            cwd=transfer.ROOT,
            check=True,
        )
        sync_directory(summary, combined / "results/summary")
        archive_directory(summary, combined / "archives/summary.zip")
    if smoke:
        smoke_summary(combined, args.stage, jobs)
    if args.stage == "source":
        atomic_copy(summary / "transfer_metadata.json", combined / "transfer_metadata.json")
    release_root = drive if standard_layout else drive.parent
    release = release_root / "releases" / f"stage{2 if args.stage == 'source' else 3}_transfer_{args.stage}.zip"
    create_release(f"transfer_{args.stage}", combined, release, len(jobs))
    print(f"Combined results: {combined}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers-root", required=True)
    parser.add_argument("--combined-root", required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--original-python", required=True)
    parser.add_argument("--controlled-python", default=sys.executable)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args(argv)
    if args.num_workers < 1:
        parser.error("num-workers must be positive")
    if args.check and args.merge_only:
        parser.error("Choose only one of --check and --merge-only")

    workers_root = Path(args.workers_root)
    combined = Path(args.combined_root)
    try:
        jobs, validated, states = validate_workers(workers_root, args.num_workers)
    except IncompleteWorkers as error:
        print(str(error), flush=True)
        raise SystemExit(2) from error

    if args.check:
        print(f"Ready: {len(jobs)} verified jobs from {args.num_workers} workers")
        return

    merge_workers(workers_root, combined, args.num_workers, jobs, validated, states)
    if args.merge_only:
        print(f"Merged {len(jobs)} verified jobs into {combined}")
        return

    pipeline_args = SimpleNamespace(
        drive_root=combined,
        original_python=args.original_python,
        controlled_python=args.controlled_python,
        legacy_root=None,
        session_hours=11,
        sync_seconds=60,
        stage="analysis",
        worker_id=0,
        num_workers=1,
        max_jobs=None,
        dry_run=False,
        status=False,
    )
    pipeline = Pipeline(pipeline_args)
    for job in jobs:
        pipeline.restore(job)
        if not pipeline.local_valid(job):
            raise RuntimeError(f"Archived result failed local validation: {job.key}")
        if job.kind == "original":
            pipeline.assemble_original_report(job.seed)
    if (transfer.ROOT / "configs/gpu-smoke.yaml").is_file():
        smoke_summary(combined, "core", jobs)
    else:
        pipeline.analysis()
    pipeline.save_state("completed")
    create_release("core", combined, combined.parent.parent / "releases" / "stage1_core.zip", len(jobs))
    print(f"Combined results and final analysis: {combined}", flush=True)


if __name__ == "__main__":
    main()
