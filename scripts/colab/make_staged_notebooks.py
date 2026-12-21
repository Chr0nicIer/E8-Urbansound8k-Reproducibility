import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGES = {
    "core": {
        "filename": "01_reproduction.ipynb",
        "title": "E8 Stage 1 — original и corrected official/random",
        "description": "90 canonical-заданий; завершённый original seed 42 импортируется. После агрегации создаются официальный/random анализ, ESC-50 аудит и `E8/releases/stage1_core.zip`.",
        "estimate": "Оставшиеся 80 фолдов: примерно 65–78 часов на одной T4 или 16–20 часов на четырёх независимых T4. Оценка основана на original; corrected может отличаться.",
    },
    "source": {
        "filename": "02_pretraining.ipynb",
        "title": "E8 Stage 2 — US8K source-предобучение",
        "description": "9 предобучений CNN10: full/clean/random-control на сидах 42/43/44. После агрегации создаётся `E8/releases/stage2_transfer_source.zip`.",
        "estimate": "Предварительно 7–10 GPU-часов, на четырёх T4 примерно 2–3 часа. Точный темп будет измерен первыми завершёнными задачами.",
    },
    "target": {
        "filename": "03_transfer.ipynb",
        "title": "E8 Stage 3 — ESC-50 fine-tuning и анализ",
        "description": "45 fine-tuning на пяти ESC-50 фолдах. Требуется завершённый Stage 2. Создаются сравнения full−clean и random-control−clean и `E8/releases/stage3_transfer_target.zip`.",
        "estimate": "Предварительно 8–15 GPU-часов, на четырёх T4 примерно 2–5 часов. Это оценка до реального пилота.",
    },
}


def code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip() + "\n",
    }


def markdown_cell(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip() + "\n"}


def code_archive_cell():
    return code_cell("""
import hashlib
import zipfile

assert CODE_ARCHIVE.exists(), f'Загрузите архив кода вручную: {CODE_ARCHIVE}'
digest = hashlib.sha256(CODE_ARCHIVE.read_bytes()).hexdigest()
if not CODE_MARKER.exists() or CODE_MARKER.read_text() != digest:
    if PROJECT.exists():
        shutil.rmtree(PROJECT)
    PROJECT.mkdir(parents=True)
    with zipfile.ZipFile(CODE_ARCHIVE) as archive:
        assert archive.testzip() is None, 'Архив кода повреждён'
        for member in archive.infolist():
            target = (PROJECT / member.filename).resolve()
            assert PROJECT.resolve() == target or PROJECT.resolve() in target.parents
        archive.extractall(PROJECT)
    CODE_MARKER.write_text(digest)

COMMIT = 'e8775f0242cc955e990da33d4e6824dfb0b0546d'
ORIGINAL = PROJECT / 'original'
if not ORIGINAL.exists():
    subprocess.run([
        'git', 'clone',
        'https://github.com/multitel-ai/urban-sound-classification-and-comparison.git',
        str(ORIGINAL),
    ], check=True)
subprocess.run(['git', '-C', str(ORIGINAL), 'checkout', COMMIT], check=True)
actual = subprocess.check_output(['git', '-C', str(ORIGINAL), 'rev-parse', 'HEAD'], text=True).strip()
assert actual == COMMIT
assert subprocess.check_output(['git', '-C', str(ORIGINAL), 'diff'], text=True) == ''
print('Код из загруженного архива и неизменённый original-коммит проверены')
""")


def config_cell(stage):
    migration = """
RESULTS = DRIVE / 'results'
LEGACY_RESEARCH = DRIVE / 'research'
LEGACY_ORIGINAL = DRIVE / 'original_seed42'
if RESULTS.exists() and LEGACY_RESEARCH.exists():
    raise RuntimeError('Существуют E8/results и E8/research. Объедините их вручную.')
if LEGACY_RESEARCH.exists():
    try:
        os.replace(LEGACY_RESEARCH, RESULTS)
    except FileNotFoundError:
        if not RESULTS.exists():
            raise
LEGACY = RESULTS / 'original_seed42'
if LEGACY.exists() and LEGACY_ORIGINAL.exists():
    raise RuntimeError('Две копии original_seed42. Объедините их вручную.')
if LEGACY_ORIGINAL.exists():
    RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(LEGACY_ORIGINAL, LEGACY)
    except FileNotFoundError:
        if not LEGACY.exists():
            raise
WORKERS = RESULTS / 'workers'
RESEARCH = WORKERS / f'worker_{WORKER_ID:02d}'
COMBINED = RESULTS / 'combined'
""" if stage == "core" else """
TRANSFER = DRIVE / 'transfer'
RESEARCH = TRANSFER / STAGE / 'workers' / f'worker_{WORKER_ID:02d}'
COMBINED = TRANSFER / STAGE / 'combined'
"""
    return code_cell(f"""
from google.colab import drive
from pathlib import Path
import os
import shutil
import socket
import subprocess
import sys
import time

STAGE = '{stage}'
WORKER_ID = 0
NUM_WORKERS = 4
SESSION_STARTED = time.monotonic()
SESSION_HOURS = 11.0  # общий лимит от первой ячейки; 30 минут запаса до 11,5 часов
MAX_JOBS = None
if type(NUM_WORKERS) is not int or NUM_WORKERS < 1:
    raise ValueError('NUM_WORKERS должен быть положительным целым числом')
if type(WORKER_ID) is not int or not 0 <= WORKER_ID < NUM_WORKERS:
    raise ValueError(f'WORKER_ID должен быть от 0 до {{NUM_WORKERS - 1}}')

drive.mount('/content/drive')
DRIVE = Path('/content/drive/MyDrive/E8')
PROJECT = Path('/content/e8')
CODE_ARCHIVE = DRIVE / 'code/e8-colab-code.zip'
CODE_MARKER = Path('/content/e8-code.sha256')
CONTROLLED = Path('/content/venv-controlled/bin/python')
ORIGINAL_PYTHON = Path('/content/venv-original/bin/python')
{migration}
for directory in (RESEARCH, CODE_ARCHIVE.parent, DRIVE / 'cache', DRIVE / 'releases'):
    directory.mkdir(parents=True, exist_ok=True)
print('Stage:', STAGE, 'Runtime:', socket.gethostname(), 'Worker:', WORKER_ID, '/', NUM_WORKERS)
subprocess.run(['nvidia-smi'], check=True)
""")


def environment_cell(stage):
    original = """
subprocess.run([UV, 'python', 'install', '3.8'], check=True)
if not ORIGINAL_PYTHON.parent.parent.exists():
    subprocess.run([UV, 'venv', '--python', '3.8', '--seed', str(ORIGINAL_PYTHON.parent.parent)], check=True)
subprocess.run([
    UV, 'pip', 'install', '--python', str(ORIGINAL_PYTHON),
    '-r', str(PROJECT / 'artifacts/colab/requirements-colab.txt'),
], check=True)
subprocess.run([
    str(ORIGINAL_PYTHON), '-c',
    'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))',
], check=True)
""" if stage == "core" else ""
    return code_cell(f"""
subprocess.run([sys.executable, '-m', 'pip', 'install', 'uv'], check=True)
UV = shutil.which('uv') or '/usr/local/bin/uv'
subprocess.run([UV, 'python', 'install', '3.11'], check=True)
if not CONTROLLED.parent.parent.exists():
    subprocess.run([UV, 'venv', '--python', '3.11', '--seed', str(CONTROLLED.parent.parent)], check=True)
subprocess.run([
    UV, 'pip', 'install', '--python', str(CONTROLLED),
    '-r', str(PROJECT / 'requirements.txt'),
], check=True)
{original}
subprocess.run([
    str(CONTROLLED), '-c',
    'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))',
], check=True)
""")


def data_cell(stage):
    if stage == "target":
        return code_cell("""
DATASET = PROJECT / 'data/ESC-50'
DATA_ARCHIVE = DRIVE / 'cache/ESC-50-prepared.tar.gz'
def dataset_ready():
    return (DATASET / 'meta/esc50.csv').exists() and len(list(DATASET.glob('melTALNet/*.npy'))) == 2000

if not dataset_ready():
    if DATA_ARCHIVE.exists():
        print('Восстановление ESC-50 из Drive')
        DATASET.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['tar', '-xzf', str(DATA_ARCHIVE), '-C', str(DATASET.parent)], check=True)
    else:
        subprocess.run([
            str(CONTROLLED), str(PROJECT / 'e8.py'), 'prepare-esc50',
            '--download', '--mel', '--num-workers', '4',
        ], cwd=PROJECT, check=True)
assert dataset_ready(), 'Нет 2000 mel-файлов ESC-50'
if not DATA_ARCHIVE.exists():
    temporary = DATA_ARCHIVE.with_suffix(f'.tar.gz.worker{WORKER_ID}.tmp')
    subprocess.run(['tar', '-czf', str(temporary), '-C', str(DATASET.parent), 'ESC-50'], check=True)
    os.replace(temporary, DATA_ARCHIVE)
result = subprocess.run(['tar', '-tzf', str(DATA_ARCHIVE)], capture_output=True, text=True, check=True)
assert sum(name.endswith('.npy') for name in result.stdout.splitlines()) == 2000
print('ESC-50 и резервный архив проверены')
""")
    preparation = "original" if stage == "core" else "controlled"
    return code_cell(f"""
DATASET = PROJECT / 'data/UrbanSound8K'
DATA_ARCHIVE = DRIVE / 'cache/UrbanSound8K-prepared.tar.gz'
def dataset_ready():
    return (DATASET / 'metadata/UrbanSound8K.csv').exists() and len(list(DATASET.glob('melTALNet/fold*/*.npy'))) == 8732

if not dataset_ready():
    if DATA_ARCHIVE.exists():
        print('Восстановление UrbanSound8K из Drive')
        DATASET.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['tar', '-xzf', str(DATA_ARCHIVE), '-C', str(DATASET.parent)], check=True)
    elif '{preparation}' == 'original':
        ORIGINAL = PROJECT / 'original'
        preparation = 'import config; from prepare_data.urbansound8k import UrbanSound8K; d = UrbanSound8K(config.path_to_UrbanSound8K, fold=1, download=True); d.compute_melspec()'
        subprocess.run([str(ORIGINAL_PYTHON), '-c', preparation], cwd=ORIGINAL, check=True)
    else:
        subprocess.run([
            str(CONTROLLED), str(PROJECT / 'e8.py'), 'prepare',
            '--download', '--mel', '--num-workers', '4',
        ], cwd=PROJECT, check=True)
assert dataset_ready(), 'Нет 8732 mel-файлов US8K'
if not DATA_ARCHIVE.exists():
    temporary = DATA_ARCHIVE.with_suffix(f'.tar.gz.worker{{WORKER_ID}}.tmp')
    subprocess.run(['tar', '-czf', str(temporary), '-C', str(DATASET.parent), 'UrbanSound8K'], check=True)
    os.replace(temporary, DATA_ARCHIVE)
result = subprocess.run(['tar', '-tzf', str(DATA_ARCHIVE)], capture_output=True, text=True, check=True)
assert sum(name.endswith('.npy') for name in result.stdout.splitlines()) == 8732
if STAGE == 'source':
    subprocess.run([str(CONTROLLED), str(PROJECT / 'e8.py'), 'audit-esc50'], cwd=PROJECT, check=True)
print('US8K и резервный архив проверены')
""")


def run_cell(stage):
    if stage == "core":
        worker = """
elapsed_hours = (time.monotonic() - SESSION_STARTED) / 3600
remaining_hours = SESSION_HOURS - elapsed_hours
print(f'Прошло {elapsed_hours:.2f} ч; на выполнение остаётся {remaining_hours:.2f} ч')
if remaining_hours <= 0.1:
    raise RuntimeError('Лимит этой сессии исчерпан. Перезапустите notebook в новой сессии с теми же ID/N.')
command = [
    str(CONTROLLED), '-u', str(PROJECT / 'e8.py'), 'pipeline',
    '--drive-root', str(RESEARCH),
    '--original-python', str(ORIGINAL_PYTHON),
    '--controlled-python', str(CONTROLLED),
    '--worker-id', str(WORKER_ID),
    '--num-workers', str(NUM_WORKERS),
    '--session-hours', str(remaining_hours),
]
if MAX_JOBS is not None:
    command += ['--max-jobs', str(MAX_JOBS)]
subprocess.run(command, cwd=PROJECT, check=True)

aggregate_command = [
    str(CONTROLLED), str(PROJECT / 'e8.py'), 'aggregate',
    '--workers-root', str(WORKERS),
    '--combined-root', str(COMBINED),
    '--num-workers', str(NUM_WORKERS),
    '--original-python', str(ORIGINAL_PYTHON),
    '--controlled-python', str(CONTROLLED),
]
check = subprocess.run(aggregate_command + ['--check'], cwd=PROJECT)
if check.returncode == 0 and WORKER_ID == 0:
    subprocess.run(aggregate_command, cwd=PROJECT, check=True)
else:
    print('Агрегация ожидает завершения всех workers')
"""
    else:
        worker = """
elapsed_hours = (time.monotonic() - SESSION_STARTED) / 3600
remaining_hours = SESSION_HOURS - elapsed_hours
print(f'Прошло {elapsed_hours:.2f} ч; на выполнение остаётся {remaining_hours:.2f} ч')
if remaining_hours <= 0.1:
    raise RuntimeError('Лимит этой сессии исчерпан. Перезапустите notebook в новой сессии с теми же ID/N.')
command = [
    str(CONTROLLED), '-u', str(PROJECT / 'e8.py'), 'transfer-pipeline',
    '--stage', STAGE,
    '--drive-root', str(TRANSFER),
    '--controlled-python', str(CONTROLLED),
    '--worker-id', str(WORKER_ID),
    '--num-workers', str(NUM_WORKERS),
    '--session-hours', str(remaining_hours),
]
if MAX_JOBS is not None:
    command += ['--max-jobs', str(MAX_JOBS)]
subprocess.run(command, cwd=PROJECT, check=True)

aggregate_command = [
    str(CONTROLLED), str(PROJECT / 'e8.py'), 'transfer-pipeline',
    '--stage', STAGE,
    '--drive-root', str(TRANSFER),
    '--controlled-python', str(CONTROLLED),
    '--worker-id', str(WORKER_ID),
    '--num-workers', str(NUM_WORKERS),
]
check = subprocess.run(aggregate_command + ['--check'], cwd=PROJECT)
if check.returncode == 0 and WORKER_ID == 0:
    subprocess.run(aggregate_command + ['--aggregate'], cwd=PROJECT, check=True)
else:
    print('Агрегация ожидает завершения всех workers')
"""
    return code_cell(worker)


def make_notebook(stage):
    metadata = STAGES[stage]
    description = f"""
# {metadata['title']}

{metadata['description']}

**Подготовка:** вручную загрузите `e8-colab-code.zip` в `Мой диск/E8/code/e8-colab-code.zip` и этот `.ipynb` в Colab. Выберите T4 и выполняйте ячейки по порядку. Для четырёх VM создайте четыре копии с общим `NUM_WORKERS = 4` и `WORKER_ID = 0, 1, 2, 3`. Для одной VM задайте `NUM_WORKERS = 1`, `WORKER_ID = 0`.

После обрыва повторите ячейки с теми же ID/N. Corrected и transfer продолжаются после последней сохранённой эпохи; original — после последнего завершённого фолда. Не меняйте N до конца стадии и не используйте один worker-каталог в двух runtime.

**Лимит сессии:** 11 часов от первой ячейки, включая установку и скачивание. Остаётся запас около 30 минут до 11,5 часов для агрегации. Если этап не завершён, запустите новую сессию с теми же ID/N: продолжение произойдёт с Drive-checkpoints.

**Ориентировочное время:** {metadata['estimate']}

После завершения всех workers повторно выполните последнюю ячейку в копии worker 0. Release содержит таблицы, predictions, истории и окружение; полные checkpoints и логи остаются на Drive.
"""
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"name": metadata["filename"], "provenance": [], "gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python3"},
            "accelerator": "GPU",
        },
        "cells": [
            markdown_cell(description),
            config_cell(stage),
            code_archive_cell(),
            environment_cell(stage),
            data_cell(stage),
            run_cell(stage),
        ],
    }
    return notebook


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(ROOT / "notebooks"))
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "dist/e8-colab-code.zip"
    subprocess.run([sys.executable, str(ROOT / "e8.py"), "bundle"], cwd=ROOT, check=True)
    with zipfile.ZipFile(archive) as file:
        if file.testzip() is not None:
            raise RuntimeError("Code archive verification failed")
    for stage, metadata in STAGES.items():
        destination = output_dir / metadata["filename"]
        notebook = make_notebook(stage)
        destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
        with destination.open() as file:
            json.load(file)
        print(destination)


if __name__ == "__main__":
    main()
