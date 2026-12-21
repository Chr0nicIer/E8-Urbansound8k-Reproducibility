# Подготовка и воспроизведение

Здесь описаны подготовка к [основному запуску](../README.md#основной-запуск-нового-прогона) и отдельные команды для проверки каждого этапа. Для пересборки опубликованных таблиц из готовых ZIP используйте [инструкцию в results](../results/README.md#пересборка-из-готовых-релизов).

### Окружения

```bash
python e8.py setup

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Original использует отдельную Python 3.8 среду. В исходном requirements конфликтуют TensorBoard 2.3.0 и `pytorch-lightning==0.9.0`; для зафиксированного запуска используется `requirements-colab.txt` с TensorBoard 2.2.0. В нём также `opencv-python-headless` обновлён с yanked 4.4.0.42 до packaging-релиза 4.4.0.46: это тот же OpenCV 4.4.0 с готовым Python 3.8 wheel, а оригинальный код не импортирует `cv2`:

```bash
python3.8 -m venv .venv-original
source .venv-original/bin/activate
python -m pip install -r artifacts/colab/requirements-colab.txt
export MPLBACKEND=Agg
```

`original/` остаётся без изменений; его `PATH = "../data/"` указывает на корневой `data/`. Для original нужен T4 или другой GPU с compute capability не выше 7.5: исторический PyTorch 1.6/CUDA 10.2 не содержит kernels для L4 (`sm_89`) и падает с `no kernel image is available`. L4 можно использовать для controlled PyTorch 2.5.1/CUDA 12.4, но не для original seeds 43/44 без задокументированного изменения original-окружения.

### Данные и аудиты

```bash
# original preprocessing
source .venv-original/bin/activate
python e8.py prepare-original

# альтернативная подготовка в controlled-среде
source .venv/bin/activate
python e8.py prepare --download --mel --num-workers 4
python e8.py prepare-esc50 --download --mel --num-workers 4

python e8.py audit-splits --config configs/stage1/official_corrected.yaml
python e8.py audit-splits --config configs/stage1/random_corrected.yaml
python e8.py audit-esc50
```

US8K: mono, 44100 Hz, left zero-padding до 178017, 64 mel-полосы, `n_fft=2822`, `hop_length=1103`, `fmax=8000`. ESC-50 использует полные пятисекундные клипы и commit `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`.

## Поэтапный запуск

Один проверочный corrected-фолд в отдельном каталоге:

```bash
.venv/bin/python e8.py run --stage 1 --protocol random_corrected --repeat 0 --fold 1 \
  --run-root runs/e8-fold-check
```

Путь к логу печатается при запуске. Для целого этапа опустите `--protocol`, `--repeat` и `--fold`. При запуске Stage 2 и 3 по отдельности используйте один `--run-root`: Stage 3 проверяет релиз Stage 2, затем верифицирует входные веса. Ниже приведены прежние ручные команды.

```bash
source .venv-original/bin/activate
python e8.py original-all 42 43 44

source .venv/bin/activate
python e8.py corrected --config configs/stage1/official_corrected.yaml
python e8.py corrected --config configs/stage1/random_corrected.yaml

python e8.py evaluate \
  --config configs/stage1/official_corrected.yaml \
  --config configs/stage1/random_corrected.yaml \
  --original-dir artifacts/original_us8k \
  --output-dir artifacts/summary
```

Один corrected-фолд:

```bash
python e8.py corrected \
  --config configs/stage1/random_corrected.yaml \
  --repeat 0 --fold 1
```

Один source и один target transfer:

```bash
python e8.py transfer source --config configs/transfer_esc50.yaml \
  --variant full --repeat 0

python e8.py transfer target --config configs/transfer_esc50.yaml \
  --variant full --repeat 0 --fold 1 \
  --source-checkpoint artifacts/transfer_source/full/seed_42/best.pt
```

После всех transfer-запусков:

```bash
python e8.py evaluate-transfer source \
  --config configs/transfer_esc50.yaml \
  --output-dir artifacts/transfer_summary_source
python e8.py evaluate-transfer target \
  --config configs/transfer_esc50.yaml \
  --output-dir artifacts/transfer_summary_target
```

Stage 3 сохраняет парные 95% bootstrap-интервалы по каждому повтору в
`comparisons.csv`. В `comparison_summary.csv` приведены средняя разница
pooled accuracy и SD по повторам. Обе таблицы показывают число клипов и
исходных записей. Разница средних accuracy по фолдам доступна только для
полного ESC-50. Сводку можно пересобрать из готовых `predictions.csv`.

MLflow:

```bash
mlflow ui --backend-store-uri ./mlruns
```

## Измеренное время и оценки

| Этап на V100 | Заданий с измерением | Медиана задания | Диапазон | Сумма времени заданий |
|---|---:|---:|---:|---:|
| Stage 1, original | 30 | 22,5 мин | 14,0–84,0 мин | 13,70 ч |
| Stage 1, official corrected | 30 | 19,0 мин | 11,0–54,1 мин | 11,43 ч |
| Stage 1, random corrected | 30 | 20,0 мин | 10,0–66,1 мин | 12,38 ч |
| Stage 2, source | 9 | 27,1 мин | 12,6–29,4 мин | 3,68 ч |
| Stage 3, target | 45 | 6,9 мин | 1,4–9,3 мин | 4,86 ч |

Числа взяты из `runtime_seconds` в объединённых `state.json` [релизов Stage 1–3](../results/README.md#источники-и-версии). Сумма складывает длительности отдельных заданий, которые выполнялись параллельно. Она не учитывает ожидание остальных workers, подготовку, перенос файлов и финальную агрегацию как отдельные шаги.

Для T4 измерен исходный запуск одного сида. Средний интервал между стартами соседних фолдов составил 48,5 мин по девяти интервалам. Для Stage 2/3 на T4 доступны предварительные оценки из [pre-registration](pre-registration.md). Полного измеренного прогона этих этапов на T4 в локальных релизах пока нет. Для Stage 3 длительность взята из финальных записей worker. Она может отражать только последнюю попытку после возобновления и не равна полному времени аренды.
