import argparse
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = (
    "gpu_smoke.py",
    "colab/make_colab_bundle.py",
    "colab/make_staged_notebooks.py",
    "bootstrap_full_run.py",
    "rebuild_results.py",
    "audits/run.py",
    "data/prepare_us8k.py",
    "data/prepare_esc50.py",
    "original/prepare.sh",
    "original/run_fold.py",
    "original/setup.sh",
)
FILES = (
    "e8.py",
    "README.md",
    "requirements.txt",
    "requirements-original.txt",
    "artifacts/colab/requirements-colab.txt",
)


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    _ = parser.add_argument("--output", default=str(ROOT / "dist/e8-colab-code.zip"))
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / name for name in FILES]
    paths.extend(ROOT / "scripts" / name for name in SCRIPTS)
    paths.extend(sorted((ROOT / "src").rglob("*.py")))
    paths.extend(sorted((ROOT / "configs").rglob("*.yaml")))
    paths.extend(sorted((ROOT / "docs").glob("*.md")))
    temporary = output.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(paths):
                if not path.is_file():
                    raise FileNotFoundError(path)
                info = zipfile.ZipInfo(str(path.relative_to(ROOT)), date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                archive.writestr(info, path.read_bytes())
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Code archive verification failed")
    os.replace(temporary, output)
    print(f"{output}: {len(paths)} files")


if __name__ == "__main__":
    main()
