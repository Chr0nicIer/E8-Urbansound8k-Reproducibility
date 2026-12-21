# Запуск E8 с нуля на одной Linux-машине

Эта инструкция подходит для Vast.ai и локальной Linux-машины с NVIDIA GPU. Для Google Colab есть [отдельная инструкция](colab.md).

## 1. Vast.ai: SSH и передача кода

Для всех трёх этапов с исходными зависимостями выбирайте Linux x86-64 и совместимые карты, например V100 или T4. При запуске только Stage 2–3 подходят и более новые карты, если их видит PyTorch 2.5.1. Для нового полного прогона с сырыми данными, архивами и чекпоинтами планируйте порядка 100 ГБ свободного места. Это ориентир, а расход зависит от сохранённых копий и числа прогонов. Локально начните с раздела 2.

На своём компьютере выведите публичный ключ. Если пары ещё нет, сначала выполните `ssh-keygen -t ed25519 -f ~/.ssh/vast_e8`.

```bash
cat ~/.ssh/vast_e8.pub
```

Добавьте выведенную строку в Vast → Keys. Создайте инстанс с SSH и возьмите адрес, пользователя и порт из **Direct SSH Connect**. В примере замените адрес, порт и при необходимости пользователя. [Справка Vast по SSH](https://docs.vast.ai/guides/reference/faq/jupyter-ssh)

```bash
VAST_HOST='root@HOST_ИЗ_VAST'
VAST_PORT='ПОРТ_ИЗ_VAST'
ssh -i ~/.ssh/vast_e8 -p "$VAST_PORT" "$VAST_HOST"
```

На VM создайте каталог и проверьте карты и место:

```bash
mkdir -p /workspace/e8
nvidia-smi -L
df -h /workspace /dev/shm
```

В другом **локальном** терминале повторите определения `VAST_HOST` и `VAST_PORT` и выполните из корня проекта. Этот вариант передаёт текущую версию файлов из рабочего дерева, включая ещё не закоммиченные изменения. Для `rsync` программа должна быть установлена на обеих сторонах. Если на VM её нет, установите системные пакеты из раздела 2 перед копированием.

```bash
rsync -av -e "ssh -i ~/.ssh/vast_e8 -p $VAST_PORT" \
  e8.py README.md requirements.txt requirements-original.txt \
  ./src ./scripts ./configs ./docs "$VAST_HOST:/workspace/e8/"
rsync -avR -e "ssh -i ~/.ssh/vast_e8 -p $VAST_PORT" \
  ./artifacts/colab/requirements-colab.txt "$VAST_HOST:/workspace/e8/"
```

Дальше работайте на VM в `/workspace/e8`. На локальной машине выполняйте те же команды из корня своего checkout.

## 2. Linux: окружения и GPU

Для Ubuntu/Debian установите пакеты. В root-сеансе Vast опустите `sudo`. Для других дистрибутивов используйте их менеджер пакетов. На локальной машине нужен рабочий драйвер NVIDIA. Начальная проверка — `nvidia-smi -L`.

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git rsync unzip tmux libsndfile1 libgl1
```

В каталоге проекта должен быть оригинальный код на закреплённом коммите. В обычном Git checkout выполните `git submodule update --init original`. Если передали файлы через `rsync` из раздела 1, на новой VM выполните:

```bash
cd /workspace/e8
git clone https://github.com/multitel-ai/urban-sound-classification-and-comparison.git original
git -C original checkout --detach e8775f0242cc955e990da33d4e6824dfb0b0546d
```

Если команды `uv` ещё нет, установите её командой `curl -LsSf https://astral.sh/uv/install.sh | sh` и откройте новый терминал или добавьте `$HOME/.local/bin` в `PATH`. [Инструкция по установке uv](https://docs.astral.sh/uv/getting-started/installation/)

Из корня проекта выполните:

```bash
uv python install 3.11
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r requirements.txt

uv python install 3.8
uv venv --python 3.8 --seed .venv-original
uv pip install --python .venv-original/bin/python -r artifacts/colab/requirements-colab.txt
.venv/bin/python e8.py setup
```

Python 3.8 и последнее действие нужны для Stage 1. Для отдельного запуска Stage 2–3 достаточно окружения `.venv` и каталога `original/` с архитектурой модели. На современных GPU, где не работает PyTorch 1.6, запускайте Stage 2–3 отдельно. На смешанной машине для Stage 1 укажите маской только совместимые карты.

Проверьте реальное CUDA-вычисление на каждой видимой карте в обоих окружениях. Для Stage 2–3 пропустите вторую проверку.

```bash
GPU_PROBE='import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); [(print(i, torch.cuda.get_device_name(i), (torch.ones(1, device="cuda:%d" % i) + 1).item())) for i in range(torch.cuda.device_count())]'
.venv/bin/python -c "$GPU_PROBE"
.venv-original/bin/python -c "$GPU_PROBE"
```

Например, чтобы проверить Stage 1 только на физических картах 0 и 2, поставьте `CUDA_VISIBLE_DEVICES=0,2` перед вызовом интерпретатора. Пробная операция проверяет базовую совместимость CUDA. Проверочный фолд ниже дополнительно проверяет обучение.

## 3. Подготовка датасетов

Для полного воспроизведения подготовьте UrbanSound8K исходным препроцессором и ESC-50 скриптом проекта. Если UrbanSound8K уже распакован и подготовлен, используйте ту же версию mel-файлов, которую хотите закрепить за прогоном. Если старый загрузчик US8K недоступен, можно сначала скачать и распаковать датасет командой `.venv/bin/python e8.py prepare --download`, затем построить mel исходным препроцессором.

```bash
mkdir -p data
PATH="$PWD/.venv-original/bin:$PATH" .venv-original/bin/python e8.py prepare-original
.venv/bin/python e8.py prepare-esc50 --download --mel --num-workers 4
```

Для Stage 2–3 без окружения Python 3.8 замените подготовку UrbanSound8K на `.venv/bin/python e8.py prepare --download --mel --num-workers 4`. Stage 2 использует mel UrbanSound8K и CSV обоих датасетов. Stage 3 использует mel ESC-50 и проверенные веса Stage 2. Для одного Stage 1 нужны mel US8K и CSV ESC-50 для аудита при агрегации. Можно подготовить всё указанными командами и использовать их результаты для всех трёх этапов.

Проверка двух подготовленных датасетов:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path

datasets = [
    ("UrbanSound8K", "metadata/UrbanSound8K.csv", "melTALNet/fold*/*.npy", 8732),
    ("ESC-50", "meta/esc50.csv", "melTALNet/*.npy", 2000),
]
for name, metadata, pattern, expected in datasets:
    root = Path("data") / name
    count = sum(1 for _ in root.glob(pattern))
    assert (root / metadata).is_file(), f"{name}: отсутствует {metadata}"
    assert count == expected, f"{name}: {count} mel-файлов, ожидалось {expected}"
    print(f"{name}: CSV и {count} mel-файлов на месте")
PY
```

Каталоги рабочих копий ссылаются на данные в корне проекта. Для продолжения серии нужны те же пути и файлы.

## 4. Короткая GPU-проверка всех трёх этапов

После подготовки окружений и обоих датасетов выполните из корня проекта:

```bash
.venv/bin/python -u e8.py gpu-smoke
```

Команда берёт до двух видимых GPU и создаёт отдельный каталог `runs/gpu-smoke-*/`. В нём штатный координатор запускает один original, два corrected, два предобучения и два дообучения. Original и corrected ограничены одной эпохой. Предобучение и дообучение ограничены тремя. Stage 3 загружает новые веса из проверенных архивов Stage 2. Для частичных Stage 1 и Stage 3 формируется техническая сводка. Итоговые таблицы полного эксперимента требуют предсказаний по всем фолдам.

После сохранения чекпоинта первого предобучения тест намеренно завершает его дочерний процесс. Он проверяет, что Stage 2 записан как неудачный и Stage 3 ещё не начался, затем повторяет запуск. При двух картах повтор идёт на второй карте с прежними ID воркеров. На одной карте проверяется восстановление на той же карте. Проверка подтверждает возобновление по логу, сохранение прежних результатов и контрольные суммы трёх ZIP, помеченных как тестовые. Это имитация аварийного завершения процесса. Проверка ошибки памяти GPU требует реального инцидента или отдельного аппаратного стенда.

Успех фиксируется в `report.json`, логи координатора лежат в `01-interruption.log` и `02-recovery.log`. Логи отдельных заданий и чекпоинты находятся в подкаталоге `run/`. При необходимости используйте `--original-python`, `--timeout-minutes` или `--output` с новым путём. Например, для проверки пары физических карт 0 и 2:

```bash
CUDA_VISIBLE_DEVICES=0,2 .venv/bin/python -u e8.py gpu-smoke
```

## 5. Stage 1–3 с автоматическим распределением по GPU

На Vast откройте рабочее окно в уже запущенном tmux через **Ctrl+B**, затем **C**. Если tmux ещё не запущен, выполните `tmux new -s e8`. Команды выполняйте из корня проекта. Для короткой проверки corrected можно сначала прогнать один фолд в отдельном каталоге:

```bash
.venv/bin/python e8.py run --stage 1 --protocol official_corrected \
  --repeat 0 --fold 1 --run-root runs/e8-smoke
```

Полный запуск на всех GPU, которые видит PyTorch:

```bash
.venv/bin/python -u e8.py run --stage all --run-root runs/e8-run
```

Порядок команды `all` — Stage 1 → Stage 2 → Stage 3. После каждого этапа координатор проверяет полноту и собирает релиз. На новом прогоне он создаёт по одному worker на видимую карту и распределяет независимые задания между ними. На одной карте та же команда работает последовательно. Это параллелизм по фолдам и предобучениям. Одно задание выполняется на одной карте, а на Stage 2 всего девять заданий.

Если нужны отдельные этапы, выполняйте команды по очереди. Stage 2 можно запустить без Stage 1. Stage 3 требует успешной агрегации Stage 2 в том же каталоге.

```bash
.venv/bin/python -u e8.py run --stage 1 --run-root runs/e8-run
.venv/bin/python -u e8.py run --stage 2 --run-root runs/e8-run
.venv/bin/python -u e8.py run --stage 3 --run-root runs/e8-run
```

Выбор конкретных карт, здесь физические GPU 0 и 2:

```bash
CUDA_VISIBLE_DEVICES=0,2 .venv/bin/python -u e8.py run --stage all --run-root runs/e8-run
```

Число worker фиксируется при первом запуске этого `--run-root`. При продолжении с меньшим числом карт прежние worker выполняются партиями. Дополнительные карты сверх числа сохранённых worker останутся свободными. Для другого распределения с нуля используйте новый каталог. При необходимости передайте абсолютные пути через `--original-python` и `--controlled-python`. `--session-hours` задаёт лимит на один вызов worker, по умолчанию 48 часов.

Сквозной прогон нового координатора на GPU ещё не подтверждён. Опубликованные результаты получены отдельными worker с проверкой архивов и агрегацией. Если уже продолжаете старую серию, используйте её исходные команды и каталоги из [инструкции Vast](vast.md#перенос-и-продолжение-старых-прогонов).

## 6. Прогресс, возобновление и сохранение результатов

В отдельной панели или терминале из корня проекта:

```bash
nvidia-smi
tail -n 25 runs/e8-run/worker-logs/stage1/worker_*.log
```

Замените `stage1` на текущий этап. Внутри worker смотрите `state.json` и лог конкретного задания. Все пути перечислены в [карте прогона](run-layout.md).

Чтобы отключить SSH с сохранением процесса, нажмите **Ctrl+B**, затем **D**. После подключения найдите сессию через `tmux ls` и при необходимости войдите через `tmux attach -t e8`, подставив её имя. Если процесс остановился, повторите ту же команду с тем же `--run-root`. Original пропускает завершённые фолды. Corrected и transfer используют сохранённый `resume.pt`, когда он есть. Для неисправной карты можно сузить `CUDA_VISIBLE_DEVICES` и сохранить каталог прогона.

Успешный полный прогон даёт **90** заданий Stage 1, **9** Stage 2 и **45** Stage 3. Проверьте ZIP в `runs/e8-run/releases/`:

```bash
(
  cd runs/e8-run/releases &&
  sha256sum -c stage1_core.zip.sha256 \
    stage2_transfer_source.zip.sha256 stage3_transfer_target.zip.sha256
)
```

Для отдельного этапа проверьте его sidecar. На Vast скачайте релизы и контрольные суммы **до удаления инстанса**. На локальном компьютере, с переменными SSH из раздела 1:

```bash
mkdir -p e8-releases
rsync -avP -e "ssh -i ~/.ssh/vast_e8 -p $VAST_PORT" \
  "$VAST_HOST:/workspace/e8/runs/e8-run/releases/" ./e8-releases/
(cd e8-releases && sha256sum -c ./*.zip.sha256)
```

Для весов, чекпоинтов и продолжения скачайте также весь каталог прогона и сохраните подготовленные данные отдельно. При распаковке на другой машине проверьте пути к данным, на которые указывают симлинки в `code/data/` и `workspaces/`. ZIP-релизы содержат таблицы и предсказания. Веса и тренировочные состояния хранятся в каталогах этапов. Порядок пересборки таблиц описан в [указателе результатов](../results/README.md).
