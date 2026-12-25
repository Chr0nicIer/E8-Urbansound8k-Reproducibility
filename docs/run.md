# Запуск E8

Все обучающие задачи выполняются одной командой `e8.py run` и одним движком `src/runner.py`. Полный конвейер, стадия и один фолд различаются только набором выбранных задач. Алгоритмы обучения, разбиения и гиперпараметры находятся вне orchestration-кода и не меняются при выборе режима запуска.

## Самый простой запуск с нуля

На подходящей Linux VM с NVIDIA-драйвером нужны Git и Python 3. Получите проект и перейдите в его каталог:

```bash
git clone --recurse-submodules https://github.com/Chr0nicIer/E8-Urbansound8k-Reproducibility.git
cd E8-Urbansound8k-Reproducibility
```

После клонирования достаточно одной команды bootstrap:

```bash
# Установка сред и данных, unit-тесты, полный smoke Stage 1–3, обрыв и resume
python3 e8.py bootstrap --smoke --gpus 1

# На 2 или 4 GPU
python3 e8.py bootstrap --smoke --gpus 2
python3 e8.py bootstrap --smoke --gpus 4

# Полный научный прогон 90/9/45
python3 e8.py bootstrap --gpus 1 --run-root runs/e8-run
python3 e8.py bootstrap --gpus 4 --run-root runs/e8-run
```

`--gpus` ограничивает число workers. Без него используются все видимые GPU (smoke — до четырёх). Bootstrap сам устанавливает Python 3.11/3.8, две среды, original, зависимости и mel-данные, проверяет CUDA и только затем запускает `e8.py run` или `e8.py gpu-smoke`. Это единственный обязательный сценарий для преподавателя: вручную создавать venv и выбирать workers не нужно.

Для Colab откройте `notebooks/00_reproduce.ipynb` и загрузите `dist/e8-colab-code.zip` в `MyDrive/E8/code/`. В ноутбуке та же команда bootstrap с `MODE = "smoke"` или `"full"` и `GPUS = 1`. Один runtime предоставляет одну GPU. Для 2/4 независимых runtime используйте поэтапные ноутбуки `01–03` с общим Drive, одинаковым `NUM_WORKERS` и разными `WORKER_ID`.

## 1. Требования

- Linux с общим для workers каталогом проекта и результатов.
- NVIDIA GPU, совместимые с обоими стеками для Stage 1 (например T4/V100). PyTorch 1.6 original не поддерживает новые архитектуры вроде L4.
- `.venv/bin/python` — controlled Python 3.11; `.venv-original/bin/python` — original Python 3.8.
- Stage 1: `data/UrbanSound8K/metadata/UrbanSound8K.csv` и 8732 `melTALNet/fold*/*.npy`.
- Stage 2: те же US8K-файлы плюс `data/ESC-50/meta/esc50.csv` и 2000 `melTALNet/*.npy`.
- Stage 3: подготовленный ESC-50 и завершённые проверенные source-результаты Stage 2 в том же `--run-root`.

Проверить original-коммит и подготовить данные:

```bash
.venv-original/bin/python e8.py setup
.venv/bin/python e8.py prepare --download --mel --num-workers 8
.venv/bin/python e8.py prepare-esc50 --download --mel --num-workers 8
```

`prepare-original` использует вычисление mel из кода авторов; `prepare` — управляемый эквивалент с сохранёнными mel-параметрами.

## 2. Полный и поэтапный запуск

```bash
.venv/bin/python e8.py run --stage all --run-root runs/e8-run
```

Либо последовательно в том же каталоге:

```bash
.venv/bin/python e8.py run --stage 1 --run-root runs/e8-run
.venv/bin/python e8.py run --stage 2 --run-root runs/e8-run
.venv/bin/python e8.py run --stage 3 --run-root runs/e8-run
```

Это один и тот же путь: повторный вызов пропускает только задачи с проверенными манифестами. Полный план — 90 задач Stage 1, 9 Stage 2 и 45 Stage 3. Stage 1 и Stage 2 независимы; Stage 3 запускается только после Stage 2.

После полного завершения стадии автоматически создаются:

- `stageN/results/summary/` — научные таблицы;
- `stageN/environment/` — `pip freeze` и `nvidia-smi`;
- `releases/stageN_*.zip` и `.zip.sha256` — компактный проверенный release.

Reduced smoke-профиль не запускает научную агрегацию полного датасета и явно помечается `smoke_test` в state и release.

## 3. Выбор подмножества

```bash
# Один corrected-фолд
.venv/bin/python e8.py run --stage 1 --kind official_corrected \
  --repeat 0 --fold 1 --run-root runs/e8-run

# Несколько сидов original
.venv/bin/python e8.py run --stage 1 --kind original_us8k \
  --seeds 42 43 --run-root runs/e8-run

# Один transfer source
.venv/bin/python e8.py run --stage 2 --kind source \
  --variant clean --repeat 0 --run-root runs/e8-run

# Один target fold
.venv/bin/python e8.py run --stage 3 --kind target \
  --variant full --repeat 0 --fold 1 --run-root runs/e8-run
```

Фильтры: `--kind`, `--variant`, `--repeat`, `--fold`, `--seeds`. Пустой набор и противоречие `--kind`/`--stage` — ошибка. Repeat — нулевой индекс из YAML, fold — однобазовый номер. Частичный запуск не выпускает неполный release; когда остальные задачи будут завершены тем же путём, release соберётся автоматически.

## 4. Параллелизм

На одной машине coordinator определяет GPU через controlled PyTorch и запускает по worker на GPU:

```bash
.venv/bin/python e8.py run --stage all --run-root runs/e8-run
.venv/bin/python e8.py run --stage all --num-workers 2 --run-root runs/e8-run
```

Каждый worker получает отдельный `CUDA_VISIBLE_DEVICES`. Модель не шардуется, DDP не используется, batch size и сиды не меняются. Независимые задачи распределяются через общую очередь `stageN/state.json`.

На нескольких машинах с общим хранилищем:

```bash
.venv/bin/python e8.py run --stage 1 --run-root /shared/e8-run \
  --worker-id 0 --num-workers 4
# На остальных машинах: ID 1, 2, 3
```

`worker-id` означает foreground-worker, а не локальный coordinator. Все workers должны использовать один stage, run-root, configs-root и совместимые фильтры. Захват задачи и регистрация результата выполняются под файловой блокировкой. Последний завершивший worker собирает release.

Каждая запись claim содержит `host_id` (hostname + boot ID), уникальный `claim_id` и `heartbeat`. PID проверяется только на своём host; удалённые workers считаются живыми по heartbeat, который обновляется каждые 30 секунд. После 180 секунд без heartbeat claim может быть перехвачен, но удалённый PID никогда не убивается через локальный `/proc`. Прежний владелец не может запечатать результат и отметить его `completed` после потери claim. Original scratch также уникален для claim.

## 5. Состояние и проверка

```bash
# JSON: planned/completed/complete для каждой стадии
.venv/bin/python e8.py run --stage all --run-root runs/e8-run --status

# Список выбранных задач и pending/completed
.venv/bin/python e8.py run --stage 1 --kind random_corrected \
  --run-root runs/e8-run --dry-run

# Строгая проверка всех результатов и release; код 1 при ошибке
.venv/bin/python e8.py run --stage all --run-root runs/e8-run --check
```

Эти режимы взаимоисключающи и не запускают обучение. `--status` сообщает состояние, `--dry-run` показывает план, `--check` требует полной стадии и валидного ZIP.

## 6. Resume и ошибки

- **Готовая задача** пропускается только при совпадении identity, структуры результата, обязательных предсказаний и всех SHA-256 из `result_manifest.json`.
- **Corrected/transfer** продолжаются с `resume.pt` после последней сохранённой эпохи; identity в checkpoint проверяется существующим training loop.
- **Original** продолжается на уровне завершённого фолда, потому что авторский код отключает training checkpoints. Прерванный фолд начинается заново в отдельном scratch-каталоге.
- **Ошибка процесса** записывает задачу `failed` и останавливает локальный coordinator. Повтор той же команды запускает незавершённую задачу.
- **Жёсткий обрыв worker:** локальный worker и дочерний training-процесс определяются по PID + start-time; orphan process group останавливается перед повторным захватом. Удалённый worker восстанавливается по heartbeat и claim fencing без kill чужого PID.
- **Данные:** original identity включает SHA-256 `UrbanSound8K.csv`. Скачанные архивы проверяются до распаковки, частичный ESC-50 скачивается заново. Mel-файлы проверяются по форме, dtype и конечным значениям, записываются атомарно и пересоздаются при повреждении.
- **Deadline:** `--session-hours` ограничивает каждый запуск. Обучающий процесс получает SIGTERM, затем SIGKILL при необходимости. Повторный вызов продолжает прогон.
- **Смена конфигурации:** resolved YAML, config fingerprint, пути интерпретаторов и configs-root сверяются с манифестом. Для другого эксперимента нужен новый `--run-root`; override-флагов нет.

Один run-root не следует заполнять из разных копий проекта с разными алгоритмами. Файловые блокировки на сетевых/FUSE-хранилищах должны поддерживаться хранилищем; для Colab используется общий Drive, как и в прежнем сценарии.

## 7. Структура run-root

```text
runs/e8-run/
  manifest.json
  coordinator.lock
  mlruns/
  logs/stageN/worker_XX.log
  stage1/
    configs/{original_us8k,official_corrected,random_corrected}.yaml
    manifest.json
    state.json
    results/
      original_us8k/seed_S/fold_FF/
      official_corrected/repeat_RR/fold_FF/
      random_corrected/repeat_RR/fold_FF/
      summary/
      esc50_audit/
    scratch/                       # временные original report.txt
    environment/
  stage2/
    configs/transfer_esc50.yaml
    results/transfer_source/VARIANT/seed_S/
  stage3/
    configs/transfer_esc50.yaml
    results/transfer_target/VARIANT/repeat_RR/fold_FF/
  releases/
    stage1_core.zip{,.sha256}
    stage2_transfer_source.zip{,.sha256}
    stage3_transfer_target.zip{,.sha256}
```

Каждая завершённая папка задачи содержит `run.json`, обязательные артефакты и `result_manifest.json`. Манифест хранит identity, config fingerprint, provenance кода, размеры и SHA-256 итоговых файлов; `resume.pt` и `output.log` исключены из запечатанного набора, чтобы resume и добавление журнала не портили проверку.

Release включает `RELEASE.json`, `state.json`, `manifest.json`, resolved configs, environment, predictions, split/audit-файлы, histories, сводки и внутренние манифесты. Каждый член ZIP перечислен в `SHA256SUMS`. Полные `best.pt`, `resume.pt` и журналы остаются в run-root. Отдельные per-task ZIP больше не создаются.

## 8. Colab и GPU-smoke

Собрать код и ноутбуки:

```bash
.venv/bin/python e8.py notebooks
```

Загрузите `dist/e8-colab-code.zip` в `MyDrive/E8/code/`, откройте нужный `notebooks/01–03`. Для нескольких runtime задайте один `NUM_WORKERS` и разные `WORKER_ID`. Ноутбуки вызывают только `e8.py run`; отдельной команды aggregate нет.

```bash
.venv/bin/python e8.py gpu-smoke
```

Smoke создаёт сокращённый профиль Stage 1–3, использует до четырёх GPU, намеренно убивает source-процесс после checkpoint и повторяет полный запуск. Он проверяет resume, отсутствие преждевременного Stage 3, целостность результатов и releases. Требуется original Python и GPU, совместимые с обоими PyTorch-стеками.

## 9. Прочие флаги run

| Флаг | Назначение |
|---|---|
| `--original-python PATH` | Original-интерпретатор; по умолчанию `.venv-original/bin/python` |
| `--controlled-python PATH` | Controlled-интерпретатор; по умолчанию текущий `sys.executable` |
| `--session-hours H` | Положительный конечный лимит запуска, по умолчанию 48 |
| `--configs-root PATH` | Альтернативный корень базовых YAML; нужен reduced smoke и воспроизводимым профилям |
| `--num-workers N` | Число локальных workers или декларируемое число распределённых workers |
| `--worker-id I` | Foreground-worker с `0 <= I < N` |

Неизвестные флаги, сокращения опций, отрицательный repeat, нулевой fold/workers, `NaN` и бесконечный лимит отклоняются argparse. Публичных команд `original`, `original-all`, `corrected`, `transfer`, `pipeline`, `coordinate` и `aggregate` больше нет.

## 10. Разработка

```bash
ruff check --extend-select RUF100 e8.py src scripts tests
basedpyright
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg \
  .venv/bin/python -m unittest discover -s tests
```

CI устанавливает CPU PyTorch, выполняет те же проверки и проверяет Colab bundle и `--help` всех публичных команд. CPU unit-тесты не доказывают CUDA-совместимость и не заменяют реальный GPU-smoke.


## 11. Пересборка опубликованных таблиц

Для проверки уже опубликованных результатов без обучения:

```bash
.venv/bin/python scripts/rebuild_results.py
```

Команда проверяет SHA-256 релизов, пересобирает все 18 таблиц во временном каталоге и сравнивает их побайтово с `results/`. Для сохранения копий добавьте `--output-dir /path/to/rebuilt`. Прежних команд `e8.py evaluate` и `e8.py evaluate-transfer` больше нет.
