# Запуск в Google Colab

Каждый независимый runtime Colab запускает один worker. Доступность GPU и длительность сессии зависят от аккаунта и ресурсов. Для нескольких карт на одной Linux-машине см. [запуск на Linux](run-from-scratch.md). [FAQ Colab](https://research.google.com/colaboratory/faq.html)

1. В корне репозитория выполните `python e8.py bundle`. Чтобы одновременно обновить три ноутбука, используйте `python e8.py notebooks`. Загрузите `dist/e8-colab-code.zip` в `Мой диск/E8/code/e8-colab-code.zip`. Для новой серии рядом со старой задайте всем ноутбукам отдельный `DRIVE`, например `Path('/content/drive/MyDrive/E8-new')`, и используйте соответствующую папку `code/`. До завершения серии сохраняйте тот же ZIP.
2. Откройте нужный ноутбук, выберите GPU и задайте `NUM_WORKERS=1`, `WORKER_ID=0` для одной сессии. Для N сессий задайте всем одинаковое N и разные ID от 0 до N−1. Stage 1 требует совместимой с PyTorch 1.6/CUDA 10.2 карты, например T4. Ноутбуки монтируют Drive, распаковывают код, проверяют закреплённый original и устанавливают Python 3.11, а для Stage 1 также Python 3.8.
3. Выполните ячейки по порядку. При пустом кеше сначала подготовьте данные в одном runtime. Stage 1–2 используют `E8/cache/UrbanSound8K-prepared.tar.gz`, Stage 3 — `E8/cache/ESC-50-prepared.tar.gz`. Для пилота задайте `MAX_JOBS=1`, затем верните `None` и повторите конфигурационную и следующие ячейки. `SESSION_HOURS` — внутренний бюджет сессии. Colab может закрыть её раньше.
4. После сбоя запустите ячейки заново с теми же ID/N. Original повторяет прерванный фолд, corrected/transfer продолжаются с `resume.pt`. Он хранит модель, optimizer, Mixup, DataLoader и RNG. После завершения всех воркеров повторите ячейку запуска и агрегации у worker 0, если этот worker завершился первым. Ноутбук проверяет задания, ZIP и SHA-256.

| Этап | Ноутбук | Заданий | Состояние воркеров внутри `E8/` | ZIP внутри `E8/releases/` |
|---|---|---:|---|---|
| 1 | `01_reproduction.ipynb` | 90 | `results/workers/worker_XX/state.json` | `stage1_core.zip` |
| 2 | `02_pretraining.ipynb` | 9 | `transfer/source/workers/worker_XX/state.json` | `stage2_transfer_source.zip` |
| 3 | `03_transfer.ipynb` | 45 | `transfer/target/workers/worker_XX/state.json` | `stage3_transfer_target.zip` |

Stage 1 импортирует завершённый original seed 42, если он есть на Drive. Исторический `E8_Colab_From_Scratch.ipynb` из pre-registration теперь лежит как [00_original_baseline.ipynb](../notebooks/00_original_baseline.ipynb). Stage 2 независим от Stage 1. Для Stage 3 сохраните `E8/transfer/source/combined/` с проверенными архивами и состоянием Stage 2. Количество сессий Stage 3 выбирается отдельно при первом запуске.

ZIP-релизы содержат таблицы, предсказания, истории, аудиты и окружение. Полные веса, логи и MLflow остаются в рабочем дереве Drive. Скачайте ZIP и его `.zip.sha256` в один каталог и выполните `sha256sum -c ИМЯ_РЕЛИЗА.zip.sha256`. [Пересборка таблиц](../results/README.md#пересборка-из-готовых-релизов)
