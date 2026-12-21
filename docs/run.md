# Полная инструкция запуска E8

Эта инструкция объединяет запуск на Linux/Vast.ai и Google Colab, отдельные этапы, прямые команды, восстановление и полный перечень операций CLI. Используйте оглавление как маршрут: сначала выберите среду, затем подготовьте код и данные, после этого запустите весь конвейер или нужный этап.

## Оглавление

1. [Выбор среды](#выбор-среды)
2. [Linux и Vast.ai: SSH](#vastai-и-ssh)
3. [Окружения и данные](#окружение-и-данные)
4. [Полный запуск и контроль выполнения](#запуск-и-восстановление)
5. [Google Colab](#google-colab)
6. [Справочник команд](#справочник-команд)
7. [Ошибки и восстановление](#ошибки-и-восстановление)
8. [Старые прогоны и ручные команды](#ручные-команды-и-старые-прогоны)
9. [Скачивание результатов](#скачивание-и-проверка-результатов)

## Выбор среды

| Среда | Когда использовать | Параллелизм | Основной маршрут |
|---|---|---|---|
| Linux/Vast.ai | Полный контролируемый прогон и продолжительное выполнение | Координатор запускает worker на каждой видимой GPU одной VM | [SSH → настройка → `e8.py run`](#vastai-и-ssh) |
| Google Colab | Запуск ограниченными сессиями или на нескольких независимых runtime | Один worker на runtime; ID должны быть уникальны | [Настройка ноутбуков и Drive](#google-colab) |
| Локальная Linux-машина | Тот же координатор и CLI, если установлен NVIDIA-драйвер | По числу GPU, видимых PyTorch | Следуйте разделам Linux, начиная с [окружения](#окружение-и-данные) |

Для полного прогона планируйте около 100 ГБ свободного места с учётом сырых данных, архивов и чекпоинтов.

## Vast.ai и SSH

На своём компьютере при необходимости создайте ключ командой `ssh-keygen -t ed25519 -f ~/.ssh/vast_e8`. Добавьте вывод `cat ~/.ssh/vast_e8.pub` в Vast → Keys. Возьмите пользователя, адрес и порт из Direct SSH Connect. [Справка Vast](https://docs.vast.ai/guides/reference/faq/jupyter-ssh)

```bash
VAST_HOST='root@HOST_ИЗ_VAST'
VAST_PORT='ПОРТ_ИЗ_VAST'
ssh -i ~/.ssh/vast_e8 -p "$VAST_PORT" "$VAST_HOST"
```

На VM выполните `mkdir -p /workspace/e8`, `nvidia-smi -L` и `df -h /workspace /dev/shm`. Если проект ещё не на VM, повторите определения `VAST_HOST` и `VAST_PORT` в локальном терминале и передайте файлы из корня проекта. `rsync` нужен на обеих сторонах.

```bash
rsync -av -e "ssh -i ~/.ssh/vast_e8 -p $VAST_PORT" \
  e8.py README.md requirements.txt requirements-original.txt \
  ./src ./scripts ./configs ./docs "$VAST_HOST:/workspace/e8/"
rsync -avR -e "ssh -i ~/.ssh/vast_e8 -p $VAST_PORT" \
  ./artifacts/colab/requirements-colab.txt "$VAST_HOST:/workspace/e8/"
```

## Окружение и данные

Команды ниже выполняйте из корня проекта (`/workspace/e8` на Vast). Для Ubuntu/Debian понадобятся `ca-certificates curl git rsync unzip tmux libsndfile1 libgl1`. Установка — `sudo apt-get update`, затем `sudo apt-get install -y` с этим списком. В root-сеансе опустите `sudo`. На локальном Linux нужен рабочий NVIDIA-драйвер.

В Git checkout выполните `git submodule update --init original`. После передачи кода через `rsync` закрепите ту же версию:

```bash
git clone https://github.com/multitel-ai/urban-sound-classification-and-comparison.git original
git -C original checkout --detach e8775f0242cc955e990da33d4e6824dfb0b0546d
```

Если нет `uv`, используйте [официальную установку](https://docs.astral.sh/uv/getting-started/installation/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`), затем откройте новый терминал или добавьте `$HOME/.local/bin` в `PATH`.

```bash
uv python install 3.11
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv python install 3.8
uv venv --python 3.8 --seed .venv-original
uv pip install --python .venv-original/bin/python -r artifacts/colab/requirements-colab.txt
.venv/bin/python e8.py setup
```

Для Stage 2–3 достаточно Python 3.11 и каталога `original/`. Stage 1 требует также Python 3.8 и GPU, совместимый с PyTorch 1.6/CUDA 10.2, например V100 или T4. На L4 старый PyTorch падает с `no kernel image is available`. Для Stage 2–3 можно использовать L4 с совместимым PyTorch 2.5.1. Original читает `../data/`. В его окружении TensorBoard 2.3.0 заменён на 2.2.0 для Lightning 0.9.0, а `opencv-python-headless` 4.4.0.42 — на 4.4.0.46 с готовым wheel CPython 3.8 (yanked-версия требует сборки, которая ломалась на GCC 13). Код и гиперпараметры сохранены, оригинальный Python-код не импортирует `cv2`. Исторический original seed 42 на T4 использовал прежнее OpenCV-окружение. Для ручного запуска original при необходимости задайте `MPLBACKEND=Agg`.

```bash
GPU_PROBE='import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); [(print(i, torch.cuda.get_device_name(i), (torch.ones(1, device="cuda:%d" % i) + 1).item())) for i in range(torch.cuda.device_count())]'
.venv/bin/python -c "$GPU_PROBE"
.venv-original/bin/python -c "$GPU_PROBE"  # только для Stage 1
mkdir -p data
PATH="$PWD/.venv-original/bin:$PATH" .venv-original/bin/python e8.py prepare-original
.venv/bin/python e8.py prepare-esc50 --download --mel --num-workers 4
```

Если старый загрузчик US8K недоступен, сначала выполните `.venv/bin/python e8.py prepare --download`. Для отдельного Stage 2 можно использовать `prepare --download --mel --num-workers 4` из `.venv`. Stage 1 нужны mel US8K и CSV ESC-50 для аудита, Stage 2 — mel US8K и оба CSV, Stage 3 — mel ESC-50 и архивы Stage 2.

| Проверка | Ожидаемые данные |
|---|---|
| `data/UrbanSound8K` | `metadata/UrbanSound8K.csv` и 8732 файла `melTALNet/fold*/*.npy` |
| `data/ESC-50` | `meta/esc50.csv` и 2000 файлов `melTALNet/*.npy` |

US8K использует mono 44 100 Гц, левый padding до 178 017 отсчётов, 64 mel-полосы, `n_fft=2822`, `hop_length=1103`, `fmax=8000`. ESC-50 использует полные пятисекундные клипы и закреплённый коммит `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`. При продолжении сохраняйте те же файлы и пути: рабочие копии ссылаются на исходные данные.

## Запуск и восстановление

На Vast используйте `tmux new -s e8` или откройте окно в текущем tmux через **Ctrl+B**, затем **C**. Отсоединение — **Ctrl+B**, затем **D**. Подключение — `tmux ls` и `tmux attach -t e8` с нужным именем.

```bash
.venv/bin/python -u e8.py gpu-smoke
.venv/bin/python -u e8.py run --stage all --run-root runs/e8-run
# Один corrected-фолд, если нужна проверка только Stage 1
.venv/bin/python e8.py run --stage 1 --protocol official_corrected --repeat 0 --fold 1 --run-root runs/e8-fold-check
```

`gpu-smoke` берёт до двух видимых GPU. Он выполняет 1 original и 2 corrected по одной эпохе, 2 предобучения и 2 дообучения по три эпохи. После сохранения source-чекпоинта тест завершает обучающий процесс, проверяет блокировку агрегации и повторяет запуск на второй карте либо на единственной доступной. Проверяются сохранённые ID, возобновление и три тестовых ZIP. Артефакты — в `runs/gpu-smoke-*/run/`, логи и отчёт — `01-interruption.log`, `02-recovery.log`, `report.json`. Параметры — `--original-python`, `--timeout-minutes`, `--output` с новым путём. Тест имитирует падение процесса. Сквозной запуск нового координатора на GPU пока не подтверждён. Опубликованные результаты получены отдельными воркерами.

`run --stage all` запускает этапы по порядку. Можно отдельно указать `--stage 1`, `2` или `3` с тем же `--run-root`. Stage 2 независим от Stage 1, Stage 3 требует проверенный релиз и веса Stage 2 из того же каталога. На новом прогоне один worker приходится на видимую GPU. Фолды и предобучения независимы, на Stage 2 всего девять заданий. `CUDA_VISIBLE_DEVICES=0,2` выбирает карты. Для своих виртуальных сред используйте абсолютные пути `--original-python` и `--controlled-python`. `--session-hours` по умолчанию 48 часов на worker.

При сбое дождитесь выхода координатора, повторите команду с прежним `--run-root` и при необходимости исключите повреждённую карту через `CUDA_VISIBLE_DEVICES`. Число и ID воркеров закреплены. При меньшем числе карт задания идут партиями, лишние карты при увеличении числа остаются свободными. Original повторяет прерванный фолд, corrected и transfer продолжаются с сохранённой эпохи. Проверенные задания пропускаются. При ECC новая схема требует вручную исключить карту. В историческом Stage 3 worker 1 был перенесён с GPU 1 на GPU 0; все 45 заданий были завершены.

| Внутри `runs/e8-run/` | Содержимое |
|---|---|
| `manifest.json`, `code/`, `code.zip` | Версия кода, SHA-256 пакета, конфигов и требований, интерпретаторы, этапы и число воркеров |
| `worker-logs/stageN/worker_XX.log` | Прогресс. Используйте `tail -n 25` или `tail -f` и `nvidia-smi` |
| `stageN/workers/worker_XX/` | `state.json`, `environment/`, `results/…/output.log` и `resume.pt` для corrected/transfer, `archives/` |
| `stageN/combined/` | Состояние, архивы и сведённые результаты. Stage 3 берёт веса из `stage2/combined/archives/` |
| `workspaces/`, `releases/` | Рабочие копии с симлинками на данные и ZIP с таблицами, предсказаниями и `.sha256` |
| `stage1/single-fold/artifacts/` | Выход отдельного corrected-фолда. Его лог лежит в `stage1/` |

Например, путь задания в Stage 3 — `transfer_target/full/repeat_00/fold_01`. Для MLflow используйте `mlflow ui --backend-store-uri ./mlruns` в каталоге с соответствующим трекингом.

### Скачивание и проверка результатов

После полного запуска ожидаются 90, 9 и 45 заданий. Перед удалением инстанса скачайте релизы, например из локального терминала:

```bash
mkdir -p e8-releases
rsync -avP -e "ssh -i ~/.ssh/vast_e8 -p $VAST_PORT" \
  "$VAST_HOST:/workspace/e8/runs/e8-run/releases/" ./e8-releases/
(cd e8-releases && sha256sum -c ./*.zip.sha256)
```

На VM та же проверка выполняется из `runs/e8-run/releases/`. Для будущего обучения сохраните весь каталог прогона и данные отдельно. При переносе проверьте симлинки под `code/data/` и `workspaces/`. [Пересборка таблиц](../results/README.md#пересборка-из-готовых-релизов)

## Google Colab

В Colab каждый независимый runtime запускает один worker. Длительность сессии и доступность GPU зависят от аккаунта и ресурсов. Для нескольких GPU в одной VM используйте Linux-координатор выше.

### Подготовка

1. В корне проекта соберите код для Colab. Если менялись ноутбуки, пересоберите и их:

   ```bash
   python e8.py bundle
   python e8.py notebooks  # только если обновлялись ноутбуки
   ```

2. Загрузите `dist/e8-colab-code.zip` в `Мой диск/E8/code/e8-colab-code.zip`. Для новой серии используйте новую папку, например `E8-new`, во всех ноутбуках. Не заменяйте ZIP посреди серии.
3. Выберите Stage 1, 2 или 3 notebook: `01_reproduction.ipynb`, `02_pretraining.ipynb`, `03_transfer.ipynb`. Выберите GPU и выполните ноутбук сверху вниз.
4. Для одной сессии задайте `NUM_WORKERS=1`, `WORKER_ID=0`. Для N сессий задайте в каждой одинаковое N и уникальный `WORKER_ID` от 0 до N−1. Никогда не запускайте два runtime с одним ID.
5. Ноутбуки устанавливают Python 3.11, а для Stage 1 также Python 3.8, подключают Drive, проверяют закреплённую версию `original/` и готовят рабочее окружение. Stage 1 требует GPU, совместимую с PyTorch 1.6/CUDA 10.2 (например, T4); для Stage 2–3 используется Python 3.11/PyTorch 2.5.1.

### Данные, этапы и состояние

- При пустом кеше сначала выполните ячейки подготовки в одном runtime. Stage 1–2 используют `E8/cache/UrbanSound8K-prepared.tar.gz`, Stage 3 — `E8/cache/ESC-50-prepared.tar.gz`.
- `MAX_JOBS=1` ограничивает пилот одним заданием. После пилота верните `None` и выполните следующие ячейки.
- `SESSION_HOURS` задаёт внутренний бюджет worker, но Colab может остановить runtime раньше.
- Stage 2 независим от Stage 1. Stage 3 требует `E8/transfer/source/combined/` с проверенными архивами и состоянием Stage 2. Число workers для Stage 3 назначается отдельно.
- После сбоя повторите ячейки с теми же `WORKER_ID` и `NUM_WORKERS`. Завершённый original-фолд будет выполнен заново; corrected и transfer продолжаются из `resume.pt`, если checkpoint успел сохраниться. Worker 0 повторно запускает ячейку проверки и агрегации после завершения остальных, если закончил раньше.

| Этап | Число заданий | Состояние Drive | Релиз |
|---|---:|---|---|
| Stage 1 | 90 | `E8/results/workers/worker_XX/state.json` | `E8/releases/stage1_core.zip` |
| Stage 2 | 9 | `E8/transfer/source/workers/worker_XX/state.json` | `E8/releases/stage2_transfer_source.zip` |
| Stage 3 | 45 | `E8/transfer/target/workers/worker_XX/state.json` | `E8/releases/stage3_transfer_target.zip` |

Релизы содержат таблицы, predictions, history, аудит и сведения об окружении. Полные веса, логи и MLflow остаются в рабочем дереве Drive. Скачайте ZIP вместе с `.zip.sha256` и проверьте `sha256sum -c ИМЯ_РЕЛИЗА.zip.sha256`. См. [справку Colab](https://research.google.com/colaboratory/faq.html).

## Справочник команд

Запускайте команды из корня checkout. Для новых прогонов предпочтителен координатор `e8.py run`; прямые команды нужны для адресного задания или старых каталогов. Внутренние команды `pipeline`, `transfer-pipeline`, `aggregate` и `coordinate` предназначены главным образом для Colab и исторических схем. Синтаксис конкретной команды можно посмотреть через `python e8.py ИМЯ --help`; общий список — `python e8.py --help`.

### Подготовка и диагностика

| Команда | Назначение и основные параметры |
|---|---|
| `e8.py setup` | Настраивает совместимое окружение для закреплённого original-кода. |
| `e8.py prepare-original` | Подготавливает исходные данные для original Stage 1; варианты загрузки задаёт скрипт. |
| `e8.py prepare --download --mel [--data-dir PATH] [--num-workers N] [--overwrite]` | Загружает UrbanSound8K и/или строит log-mel признаки. Можно указать `--download` и `--mel` отдельно. |
| `e8.py prepare-esc50 --download --mel [--data-dir PATH] [--num-workers N] [--overwrite]` | Загружает ESC-50 и/или строит признаки. |
| `e8.py gpu-smoke [--original-python PATH] [--timeout-minutes N] [--output PATH]` | Минимально проверяет GPU-запуск, искусственное прерывание, восстановление и release ZIP; используйте новый output path. |
| `e8.py audit-splits --config YAML` | Формирует аудит разбиений Stage 1 для заданного протокола. |
| `e8.py audit-esc50 [параметры скрипта]` | Проверяет пересечения метаданных UrbanSound8K и ESC-50. |
| `e8.py bundle` | Создаёт Colab ZIP в `dist/`. |
| `e8.py notebooks` | Пересобирает staged Colab notebooks. |

### Координатор: обычный запуск, этапы и один fold

```bash
# Весь конвейер Stage 1 → Stage 2 → Stage 3
.venv/bin/python -u e8.py run --stage all --run-root runs/e8-run

# Один этап в том же каталоге: повторное выполнение продолжает прежний прогон
.venv/bin/python -u e8.py run --stage 1 --run-root runs/e8-run
.venv/bin/python -u e8.py run --stage 2 --run-root runs/e8-run
.venv/bin/python -u e8.py run --stage 3 --run-root runs/e8-run

# Один corrected fold для проверки (используйте отдельный run-root)
.venv/bin/python e8.py run --stage 1 --protocol official_corrected \
  --repeat 0 --fold 1 --run-root runs/e8-fold-check
```

Подкоманда `run` принимает `--stage all|1|2|3`, `--run-root`, `--original-python`, `--controlled-python`, `--session-hours`. `--protocol`, `--repeat` и `--fold` используются только вместе для одного corrected fold Stage 1. Переменная `CUDA_VISIBLE_DEVICES=0,2` ограничивает видимые карты; координатор запускает один worker на каждую видимую GPU. При меньшем числе карт задания выполняются партиями. Число workers фиксируется в manifest при первом запуске.

### Прямое обучение и оценка

| Команда | Назначение |
|---|---|
| `e8.py original --fold FOLD --seed SEED` | Один fold оригинального Stage 1 в закреплённом окружении. |
| `e8.py original-all [SEED ...]` | Original Stage 1 для указанных сидов; без списка используется seed 42. |
| `e8.py corrected --config YAML [--repeat N] [--fold N]` | Corrected Stage 1; без repeat/fold запускает все комбинации конфига. Выбор checkpoint идёт по validation. |
| `e8.py transfer source --config YAML --variant full|clean|random-control --repeat N` | Предобучение Stage 2, один источник/вариант и repeat. |
| `e8.py transfer target --config YAML --variant full|clean|random-control --repeat N --fold 1..5 --source-checkpoint PATH` | Дообучение Stage 3 от соответствующего source checkpoint. |
| `e8.py evaluate --config YAML` (повторяемый параметр) `[--original-dir PATH] [--output-dir PATH]` | Собирает таблицы Stage 1 из сохранённых результатов и original reports. |
| `e8.py evaluate-transfer source|target --config YAML --output-dir PATH` | Собирает таблицы Stage 2 или Stage 3. |

Прямые команды обучения используют каталоги, заданные YAML. Они не дают изоляции и фиксации полного запуска на уровне координатора. Для продолжения предпочтительно использовать прежний `--run-root`.

### Низкоуровневые команды workers и агрегации

| Команда | Роль |
|---|---|
| `e8.py pipeline --stage all|original|corrected|analysis --drive-root PATH --worker-id I --num-workers N` | Исторический/Colab Stage 1 worker. Дополнительно: `--session-hours`, `--sync-seconds`, `--max-jobs`, `--status`, `--dry-run`, `--original-python`, `--controlled-python`. |
| `e8.py transfer-pipeline --stage source|target --drive-root PATH --worker-id I --num-workers N` | Исторический/Colab Stage 2–3 worker. Дополнительно поддерживает `--session-hours`, `--sync-seconds`, `--max-jobs`, `--preflight`, `--check`, `--aggregate`, `--dry-run` и пути интерпретаторов. |
| `e8.py aggregate --workers-root PATH --combined-root PATH --num-workers N --original-python PATH` | Проверяет и объединяет Stage 1 workers; `--check` только проверяет, `--merge-only` только объединяет после проверки. Не задавайте оба флага. |
| `e8.py coordinate --run-root PATH --stage all|core|source|target` | Ранний координатор исторической раскладки; новые запуски выполняйте через `e8.py run`. |

У исторических пайплайнов `--check` подтверждает готовность данных к сборке, `--aggregate` выполняет сборку, `--preflight` проверяет окружение до заданий, `--max-jobs 1` ограничивает запуск пилотом. Не переносите worker ID или каталог между разными layout. Подробности существующих прогонов — ниже.

## Ошибки и восстановление

1. **Обычный обрыв сессии/процесса.** Дождитесь выхода старого координатора. Повторите ту же команду с прежним `--run-root`; не удаляйте `runs/e8-run`. Валидированные задания будут пропущены.
2. **Ошибка worker.** Откройте `runs/e8-run/worker-logs/stageN/worker_XX.log`, затем соответствующий `stageN/workers/worker_XX/results/.../output.log`. Исправьте конкретную причину, после чего повторите прежний запуск. Агрегация должна блокироваться, пока набор заданий неполный или архив повреждён.
3. **CUDA ECC / неисправная GPU.** Остановите старый координатор и исключите физическую карту из видимых устройств, например `CUDA_VISIBLE_DEVICES=0,2,3`. Запустите тот же stage с прежним run-root. Координатор сохраняет логические worker IDs и может перераспределить незавершённые задания; GPU с повторной ECC-ошибкой не включайте.
4. **`CUDA-capable device busy or unavailable`.** Проверьте, что прежний процесс завершён (`nvidia-smi`), и что карту не занимают другие процессы. Если причина ECC — исключите карту. Повторная ошибка может требовать перезапуска инстанса; не удаляйте рабочий каталог.
5. **Недостаток диска/памяти или таймаут сессии.** Проверьте `df -h /workspace /dev/shm`, GPU через `nvidia-smi`, и лог worker. Продолжайте с тем же run-root после освобождения ресурсов. Не меняйте число workers внутри существующего запуска.
6. **Несовпадение manifest, layout или fingerprint.** Не смешивайте новый код с незавершённым историческим run-root. Верните исходный snapshot и команду соответствующего layout либо начните отдельный run-root для нового запуска.
7. **Неполный Stage 2.** Не запускайте Stage 3 до проверенного source release. Исправьте/перезапустите недостающие source jobs, проверьте агрегирование, затем запускайте Stage 3.
8. **Colab отключился.** Повторно запустите ноутбук с теми же Drive, `WORKER_ID`, `NUM_WORKERS` и ZIP. Не начинайте новую серию в той же папке Drive с другим кодом.
9. **Повреждённый release ZIP.** Не агрегируйте его и не удаляйте worker archives. Повторите `--check`/агрегацию после восстановления передачи или повторного выполнения повреждённого задания; скачанный файл проверьте через SHA-256.

После завершения всех workers запускайте проверку и агрегацию предусмотренной для выбранного маршрута командой. Для координатора это делает сам coordinator; для ручного/Colab запуска используйте `--check`, затем `--aggregate` (или `aggregate --check` для Stage 1) и скачивайте релиз только после успешной проверки.

## Ручные команды и старые прогоны

Сохраняйте исходный снимок, дерево воркеров и `--num-workers`. Ранний координатор `e8.py coordinate` использовал `core/` и `transfer/{source,target}/`. Stage 1 запускался через `pipeline --stage all`, проверялся `aggregate --check` и собирался `aggregate`. Stage 2–3 используют `transfer-pipeline --stage source|target` с `--preflight`, затем пробным `--max-jobs 1`, полным запуском, `--check` и `--aggregate`. Старые пути снимков перечислены в [результатах](../results/README.md#источники-и-версии). Исторические рабочие каталоги Stage 3 на Vast назывались `/workspace/e8-target-*`.

Если нужен прямой запуск эксперимента из корня, используйте следующие команды. Для `corrected` опустите `--repeat` и `--fold` для всех фолдов выбранного конфига:

```bash
.venv-original/bin/python e8.py original --seed 42 --fold 1
.venv-original/bin/python e8.py original-all 42 43 44
.venv/bin/python e8.py corrected --config configs/stage1/random_corrected.yaml --repeat 0 --fold 1
.venv/bin/python e8.py transfer source --config configs/transfer_esc50.yaml --variant full --repeat 0
.venv/bin/python e8.py transfer target --config configs/transfer_esc50.yaml --variant full --repeat 0 --fold 1 \
  --source-checkpoint artifacts/transfer_source/full/seed_42/best.pt
for protocol in official_corrected random_corrected; do
  .venv/bin/python e8.py audit-splits --config "configs/stage1/$protocol.yaml"
done
.venv/bin/python e8.py audit-esc50
```

Агрегация прямого прогона использует `evaluate` и `evaluate-transfer source|target`. [Образцы команд](../results/README.md#пересборка-из-готовых-релизов) используют распакованные ZIP. Для прямого прогона передайте исходные YAML и каталоги `artifacts/`, где сохранены выходы.

Если данные в Google Drive, выполните `rclone config`. На сервере без браузера ответьте `n` на запрос локальной авторизации, выполните предложенную команду `rclone authorize ...` на компьютере с браузером и вставьте её вывод в `config_token>` на сервере.
