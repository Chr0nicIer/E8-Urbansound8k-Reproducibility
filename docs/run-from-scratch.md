# Запуск на Linux и Vast.ai

Локально начните с [окружения](#окружение-и-данные). Для Google Colab используйте [ноутбуки](colab.md). Для полного прогона планируйте около 100 ГБ свободного места с учётом сырых данных, архивов и чекпоинтов.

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

При сбое дождитесь выхода координатора, повторите команду с прежним `--run-root` и при необходимости исключите повреждённую карту через `CUDA_VISIBLE_DEVICES`. Число и ID воркеров закреплены. При меньшем числе карт задания идут партиями, лишние карты при увеличении числа остаются свободными. Original повторяет прерванный фолд, corrected и transfer продолжаются с сохранённой эпохи. Проверенные задания пропускаются. При ECC новая схема требует вручную исключить карту. На историческом Stage 3 так перенесли worker 1 на GPU 0 и завершили 45/45 заданий.

| Внутри `runs/e8-run/` | Содержимое |
|---|---|
| `manifest.json`, `code/`, `code.zip` | Версия кода, SHA-256 пакета, конфигов и требований, интерпретаторы, этапы и число воркеров |
| `worker-logs/stageN/worker_XX.log` | Прогресс. Используйте `tail -n 25` или `tail -f` и `nvidia-smi` |
| `stageN/workers/worker_XX/` | `state.json`, `environment/`, `results/…/output.log` и `resume.pt` для corrected/transfer, `archives/` |
| `stageN/combined/` | Состояние, архивы и сведённые результаты. Stage 3 берёт веса из `stage2/combined/archives/` |
| `workspaces/`, `releases/` | Рабочие копии с симлинками на данные и ZIP с таблицами, предсказаниями и `.sha256` |
| `stage1/single-fold/artifacts/` | Выход отдельного corrected-фолда. Его лог лежит в `stage1/` |

Например, путь задания в Stage 3 — `transfer_target/full/repeat_00/fold_01`. Для MLflow используйте `mlflow ui --backend-store-uri ./mlruns` в каталоге с соответствующим трекингом.

После полного запуска ожидаются 90, 9 и 45 заданий. Перед удалением инстанса скачайте релизы, например из локального терминала:

```bash
mkdir -p e8-releases
rsync -avP -e "ssh -i ~/.ssh/vast_e8 -p $VAST_PORT" \
  "$VAST_HOST:/workspace/e8/runs/e8-run/releases/" ./e8-releases/
(cd e8-releases && sha256sum -c ./*.zip.sha256)
```

На VM та же проверка выполняется из `runs/e8-run/releases/`. Для будущего обучения сохраните весь каталог прогона и данные отдельно. При переносе проверьте симлинки под `code/data/` и `workspaces/`. [Пересборка таблиц](../results/README.md#пересборка-из-готовых-релизов)

## Ручные команды и старые прогоны

Сохраняйте исходный снимок, дерево воркеров и `--num-workers`. Ранний координатор `e8.py coordinate` использовал `core/` и `transfer/{source,target}/`. Stage 1 запускался через `pipeline --stage all`, проверялся `aggregate --check` и собирался `aggregate`. Stage 2–3 используют `transfer-pipeline --stage source|target` с `--preflight`, затем пробным `--max-jobs 1`, полным запуском, `--check` и `--aggregate`. Старые пути снимков перечислены в [результатах](../results/README.md#источники-и-версии). Исторические рабочие каталоги Stage 3 на Vast назывались `/workspace/e8-target-*`.

Если нужен прямой запуск эксперимента из корня, используйте следующие команды. Для `corrected` опустите `--repeat` и `--fold` для всех фолдов выбранного конфига:

```bash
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
