# E8 — UrbanSound8K и корректность оценки

Кольцов Дмитрий · Deep Learning, НИУ ВШЭ · 2026

Проект воспроизводит CNN10 from scratch из Table I статьи Arnault et al., сравнивает официальное и случайное разбиение UrbanSound8K и проверяет влияние общих источников записи на перенос в ESC-50.

[Финальный отчёт](docs/report/report.pdf) · [Pre-registration](docs/pre-registration.md) · [Результаты](results/README.md) · [Запуск](docs/run.md) · [Журнал решений](docs/DECISIONS.md)

## Запуск одной командой на чистой VM

Нужны Linux, Git, Python 3, NVIDIA-драйвер и GPU, совместимые с original PyTorch 1.6 (например T4/V100; L4 для original не подходит). Сначала получите проект:

```bash
git clone --recurse-submodules https://github.com/Chr0nicIer/E8-Urbansound8k-Reproducibility.git
cd E8-Urbansound8k-Reproducibility
```

Затем одна команда bootstrap скачает данные, установит две среды и запустит выбранную проверку или эксперимент:

```bash
# Полный smoke: среды + данные + unit-тесты + Stage 1–3 + обрыв и resume
python3 e8.py bootstrap --smoke --gpus 1

# То же на 2 или 4 GPU
python3 e8.py bootstrap --smoke --gpus 2
python3 e8.py bootstrap --smoke --gpus 4

# Полный научный прогон 90/9/45; --gpus задаёт число workers
python3 e8.py bootstrap --gpus 1 --run-root runs/e8-run
python3 e8.py bootstrap --gpus 4 --run-root runs/e8-run
```

Без `--gpus` используются все видимые GPU (для smoke — до четырёх). Первый запуск занимает время прежде всего из-за скачивания US8K; сам smoke после подготовки занимает несколько минут. Полный прогон — не smoke и требует десятки GPU-часов.

Для Colab откройте `notebooks/00_reproduce.ipynb`: после загрузки `dist/e8-colab-code.zip` в `MyDrive/E8/code/` весь запуск также выполняется одной командой `bootstrap`. Один Colab-runtime даёт одну GPU; сценарии 2/4 runtime описаны в [docs/run.md](docs/run.md).

Если среды и mel-данные уже установлены:

```bash
.venv/bin/python e8.py gpu-smoke --gpus 2
.venv/bin/python e8.py run --stage all --run-root runs/e8-run
```

## Проверенные результаты

| Этап | Содержание | Статус прежнего полного прогона |
|---|---|---|
| Stage 1 | Original и corrected official/random | 90/90, [таблицы](results/stage1) |
| Stage 2 | Source-предобучение full/clean/random-control | 9/9, [таблицы](results/stage2) |
| Stage 3 | Fine-tuning и оценка ESC-50 | 45/45, [таблицы](results/stage3) |

Средняя corrected accuracy — **79,00%** на official и **95,37%** на random. Все 18 опубликованных таблиц пересобираются из ZIP одной командой:

```bash
.venv/bin/python scripts/rebuild_results.py
```

Подробности и ограничения выводов — в [results/README.md](results/README.md). Опубликованные таблицы и release-архивы в `results/` не изменяются; `original/` и исходные данные при инфраструктурных изменениях не перезаписываются.

## Поэтапный и распределённый запуск

```bash
.venv/bin/python e8.py run --stage 1 --run-root runs/e8-run
.venv/bin/python e8.py run --stage 2 --run-root runs/e8-run
.venv/bin/python e8.py run --stage 3 --run-root runs/e8-run

# Один фолд тем же движком
.venv/bin/python e8.py run --stage 1 --kind official_corrected \
  --repeat 0 --fold 1 --run-root runs/e8-run

# Состояние, план и строгая проверка
.venv/bin/python e8.py run --stage all --run-root runs/e8-run --status
.venv/bin/python e8.py run --stage all --run-root runs/e8-run --dry-run
.venv/bin/python e8.py run --stage all --run-root runs/e8-run --check
```

Workers используют общую очередь и пишут в один `stageN/results`. Для нескольких VM применяются `host_id`, heartbeat и `claim_id`, поэтому чужой PID не проверяется через локальный `/proc`, а устаревший владелец не может запечатать результат. Последний worker автоматически запускает анализ и выпускает release.

## Структура

- `src/runner.py` — единый планировщик задач, GPU-coordinator, состояние, resume, анализ и releases.
- `src/experiment_task.py` — внутренний адаптер одного обучающего процесса.
- `src/results.py`, `src/io_utils.py` — контракты результатов, SHA-256, атомарная запись и блокировки.
- `src/data/`, `src/training/`, `src/experiments/`, `src/evaluation/` — алгоритмы выборки, обучения и метрик.
- `configs/` — сиды, фолды и гиперпараметры.
- `scripts/` — bootstrap, подготовка и проверка данных, Colab, smoke и пересборка результатов.
- `original/` — закреплённый submodule авторов; `results/` — опубликованные результаты; `runs/` — новые прогоны.

## Проверки

```bash
ruff check --extend-select RUF100 e8.py src scripts tests
basedpyright
.venv/bin/python -m unittest discover -s tests
```

Выполнены **50 unit-тестов**, ruff, basedpyright `0/0/0`, реальный GPU-smoke Stage 1–3 на двух V100, staged-запуск, два независимых worker и hard-kill с orphan cleanup/resume. CI выполняет статические проверки и собирает Colab ZIP; она не заменяет GPU-smoke.
