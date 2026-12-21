# Опубликованные результаты E8

Средняя test accuracy по фолдам для corrected-протокола составила **79,00%** на официальном разбиении и **95,37%** на случайном. Разница составила **16,37 п.п.** В случайных фолдах 85,78% тестовых клипов имели общий источник с train по паре `(fsID, classID)`. В официальных фолдах таких пересечений не было. Это сравнение двух протоколов разбиения. Разница включает эффекты разбиения помимо пересечения записей.

Для Stage 2 опубликованы сводки девяти предобучений. Для Stage 3 проверены все 45 фолдов ESC-50. Средняя test accuracy по трём повторам составила **83,05%** для clean, **83,65%** для full и **84,38%** для random-control.

## Протоколы и выводы

**Stage 1.** Original повторяет статью на 10 официальных фолдах US8K с сидами 42/43/44 и выбирает лучшую эпоху по test. Official corrected сохраняет внешние фолды, random corrected использует стратифицированное разбиение по клипам. Оба corrected-протокола выделяют validation внутри train по группам `fsID`, выбирают эпоху по validation и оценивают test после обучения. Official запрещает пересечения development/test по паре `(fsID, classID)` и регистрирует межклассовые совпадения `fsID`. Разница original и official corrected описывает смену процедуры целиком, включая состав train.

**Stage 2–3.** `full` предобучается на всей выборке US8K, `clean` исключает общие с ESC-50 источники, `random-control` случайно сокращает непересекающиеся данные до того же размера train и validation, что и `clean`. Три сида на вариант, в Stage 3 — пять официальных фолдов на сид. Validation внутри train группируется по `src_file`. Четыре источника, общие для нескольких официальных фолдов ESC-50, отражены в аудите.

Аудит выявил 94 общих идентификатора и 106 из 2000 клипов ESC-50. На общих клипах `full − clean` дал **+1,57 п.п.** при ставке +1–5 п.п., по всему ESC-50 — **+0,60 п.п.** при ставке 0–2 п.п. По средней accuracy `random-control` ближе к `full` (0,73 п.п.), чем к `clean` (1,33 п.п.). Это верно для двух из трёх сидов. Все три 95% интервала `full − clean` на общих клипах включают ноль. У `random-control − clean` прибавка на общих клипах составила +4,40 п.п. с интервалами, включающими или касающимися нуля. На остальных клипах средняя разница +1,16 п.п. Устойчивый причинный эффект общих записей не установлен. Парный bootstrap по `src_file` рассчитывается отдельно для каждого сида и условен на обученных моделях. Сводка показывает среднее и SD между повторами. Разница средних accuracy по фолдам относится к полному ESC-50.

Гипотезы и ставки см. в [pre-registration](../docs/pre-registration.md), решения — в [журнале](../docs/DECISIONS.md), план дополнительной проверки — в [Stage 3 follow-up](../docs/stage3-follow-up.md). [Финальный отчёт (PDF)](../docs/report/report.pdf).

## Указатель таблиц

| Что проверяется | Файлы | Пересборка |
|---|---|---|
| Original CNN10, средняя accuracy по фолдам и разброс для каждого сида | [original_summary.csv](stage1/original_summary.csv) | [Stage 1](#пересборка-из-готовых-релизов) из трёх original-отчётов |
| Corrected, метрики каждого повтора и сводка протоколов | [metrics_by_repeat.csv](stage1/metrics_by_repeat.csv), [summary.csv](stage1/summary.csv) | Stage 1 из predictions |
| Разница random − official и парные интервалы | [random_minus_official_by_repeat.csv](stage1/random_minus_official_by_repeat.csv), [random_minus_official_summary.csv](stage1/random_minus_official_summary.csv) | Stage 1 из предсказаний для совпадающих клипов |
| Сравнение выбора эпохи по test и validation | [original_vs_official_corrected.csv](stage1/original_vs_official_corrected.csv) | Stage 1 из original-отчётов и corrected predictions |
| Пересечения в официальных фолдах | [official_fold_fsid_overlap.csv](stage1/official_fold_fsid_overlap.csv) | Stage 1 из official corrected predictions |
| Точность по классам и подгруппам с пересечениями | [random_overlap_subgroups.csv](stage1/random_overlap_subgroups.csv), [random_overlap_by_class.csv](stage1/random_overlap_by_class.csv), [official_vs_random_by_class.csv](stage1/official_vs_random_by_class.csv) | Stage 1 из corrected predictions и столбцов аудита |
| Параметры и границы сравнения Stage 1 | [evaluation_manifest.json](stage1/evaluation_manifest.json) | Stage 1 из YAML и числа повторов |
| Девять предобучений и описание пересечений US8K с ESC-50 | [source_pretraining_summary.csv](stage2/source_pretraining_summary.csv), [transfer_metadata.json](stage2/transfer_metadata.json) | [Stage 2](#пересборка-из-готовых-релизов) из `run.json` и `source_manifest.json` |
| Метрики ESC-50 по повторам и общая сводка | [metrics_by_repeat.csv](stage3/metrics_by_repeat.csv), [summary.csv](stage3/summary.csv) | Stage 3 из predictions по пяти фолдам каждого повтора |
| Парные контрасты, 95% интервалы и сводка между сидами | [paired_comparisons_by_repeat.csv](stage3/paired_comparisons_by_repeat.csv), [paired_comparison_summary.csv](stage3/paired_comparison_summary.csv) | Stage 3 из совпадающих клипов внутри каждого сида |
| Протокол и границы оценок transfer | [evaluation_manifest.json](stage3/evaluation_manifest.json) | Stage 3 из transfer YAML и способа группировки |

[График Stage 1](stage1/official_vs_random.svg) построен по `summary.csv`. Он показывает среднюю test accuracy по фолдам и выборочное стандартное отклонение между тремя повторами. Его можно воспроизвести в [ноутбуке анализа](../notebooks/04_analysis.ipynb).

На Stage 1 команда `evaluate` генерирует **10 CSV и один JSON**. Для основной оценки обычно достаточно `original_summary.csv`, `summary.csv`, `random_minus_official_by_repeat.csv` и `original_vs_official_corrected.csv`. Остальные сохраняют разбивку по сидам, сводку разницы и диагностику пересечений. В частности, два файла по классам отвечают на разные вопросы: `official_vs_random_by_class.csv` сравнивает official и random, а `random_overlap_by_class.csv` делит только random на подгруппы с пересечением и без него.

## Источники и версии

| Этап | Релиз и точная версия | Конфиги в репозитории |
|---|---|---|
| Stage 1 | [Метаданные ZIP](stage1/release.json). Снимок `runs/stage1-v100-fresh/code` даёт тот же отпечаток протокола, который указан в релизе. | [Original](../configs/stage1/original_us8k.yaml), [official corrected](../configs/stage1/official_corrected.yaml), [random corrected](../configs/stage1/random_corrected.yaml) |
| Stage 2 | [Метаданные ZIP](stage2/release.json). Распакованный `dist/e8-transfer-audited-code.zip` с закреплённым `original/` даёт отпечаток протокола из релиза. | [Transfer](../configs/transfer_esc50.yaml) |
| Stage 3 | [Метаданные ZIP](stage3/release.json). Тот же проверенный снимок `dist/e8-transfer-audited-code.zip`, что у Stage 2. Полные веса и чекпоинты сохранены отдельно в `../stage3_full.tar`. | [Transfer](../configs/transfer_esc50.yaml) |

Пути ведут к локальным копиям. Для пересборки на другой машине нужны три ZIP-релиза. SHA-256 указан в метаданных. Конфиги совпадают со снимками побайтно, версия `original/` закреплена подмодулем.

## Скачать проверочные архивы

Компактные архивы доступны в репозитории и содержат артефакты для проверки опубликованных таблиц без повторного обучения. После клонирования репозитория они находятся в `results/releases/`; размер всех трёх — около 10,2 MiB. Ниже приведены ссылки, точные размеры и контрольные суммы.

| Этап | Архив | Размер | SHA-256 |
|---|---|---:|---|
| Stage 1 | [stage1_core.zip](releases/stage1_core.zip) | 4 288 683 байта | `ccecafe152da2468f317f930c48061a4dcb2ea79efb5f998258abc633f2ef247` |
| Stage 2 | [stage2_transfer_source.zip](releases/stage2_transfer_source.zip) | 381 680 байт | `1259a0cb9afc2711840cc532886c463e9f5799881547ff28268545f3e184fcfe` |
| Stage 3 | [stage3_transfer_target.zip](releases/stage3_transfer_target.zip) | 6 037 000 байт | `05a793fd73a5335078e5da42773ca086d73386f2ac1587508598453c53dedb61` |

Проверить архивы после клонирования можно так:

```bash
sha256sum -c <<'EOF'
ccecafe152da2468f317f930c48061a4dcb2ea79efb5f998258abc633f2ef247  results/releases/stage1_core.zip
1259a0cb9afc2711840cc532886c463e9f5799881547ff28268545f3e184fcfe  results/releases/stage2_transfer_source.zip
05a793fd73a5335078e5da42773ca086d73386f2ac1587508598453c53dedb61  results/releases/stage3_transfer_target.zip
EOF
```

Архивы содержат predictions, отчёты, метаданные, аудиты и истории, требуемые для пересборки сводок; они не содержат checkpoint-весов. Полная копия весов Stage 3 — отдельный локальный архив примерно 4,62 GiB и для проверки опубликованных таблиц не нужна. Stage 2 сохраняет `run.json`, `source_manifest.json` и `history.csv`; source-предобучение не создаёт `predictions.csv`.

## Измеренное время

| Задания на V100 | Число | Медиана, мин | Диапазон, мин | Сумма, ч |
|---|---:|---:|---:|---:|
| Stage 1 original | 30 | 22,5 | 14,0–84,0 | 13,70 |
| Stage 1 official corrected | 30 | 19,0 | 11,0–54,1 | 11,43 |
| Stage 1 random corrected | 30 | 20,0 | 10,0–66,1 | 12,38 |
| Stage 2 | 9 | 27,1 | 12,6–29,4 | 3,68 |
| Stage 3 | 45 | 6,9 | 1,4–9,3 | 4,86 |

Сумма по таймеру воркеров (`state.json`) — **46,05 ч**. По внутренним таймерам заданий (`run.json`) — **45,39 ч**. Это сумма длительностей отдельных заданий. Подготовка данных, отдельные шаги передачи и агрегации, ожидание других воркеров и аренда считаются отдельно. Запись воркера после восстановления может отражать только последнюю попытку. На T4 отдельно измерены девять интервалов между стартами original-фолдов: среднее 48,5 мин, от первого до десятого старта 7 ч 16 мин 15 с. Время последнего фолда и полный замер transfer на T4 отсутствуют. [Оценки для T4](../docs/pre-registration.md#7-бюджет-и-план)

## Пересборка из готовых релизов

Из корня проекта в bash с активированным **controlled** окружением выполните блок ниже. Для каждого ZIP нужны только отчёты, предсказания и метаданные, которые уже находятся в архиве. Если ZIP лежат в другом месте, подставьте их пути в первые три переменные. Блок записывает пересобранные сводки во временный каталог.

В выпущенных ZIP сводки лежат под именами, действовавшими на момент выпуска. Блок ниже пересчитывает таблицы из исходных артефактов и сравнивает их с файлами под текущими именами в `results/`.

```bash
(
set -eu

stage1_zip=results/releases/stage1_core.zip
stage2_zip=results/releases/stage2_transfer_source.zip
stage3_zip=results/releases/stage3_transfer_target.zip
scratch=$(mktemp -d)

python - "$scratch" "$stage1_zip" "$stage2_zip" "$stage3_zip" <<'PY'
import hashlib
import json
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

import yaml

scratch, stage1_zip, stage2_zip, stage3_zip = map(Path, sys.argv[1:])
for stage, archive in (("stage1", stage1_zip), ("stage2", stage2_zip), ("stage3", stage3_zip)):
    expected = json.loads(Path(f"results/{stage}/release.json").read_text())
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != expected["archive_sha256"]:
        raise SystemExit(f"Checksum mismatch for {archive}")
    with ZipFile(archive) as release:
        release.extractall(scratch / stage)

shutil.copytree("configs/stage1", scratch / "configs/stage1")
(scratch / "artifacts").symlink_to(scratch / "stage1/results", target_is_directory=True)
config = yaml.safe_load(Path("configs/transfer_esc50.yaml").read_text())
config["source_output_dir"] = str(scratch / "stage2/results/transfer_source")
config["target_output_dir"] = str(scratch / "stage3/results/transfer_target")
(scratch / "configs/transfer_esc50.yaml").write_text(yaml.safe_dump(config))
PY

python e8.py evaluate \
  --config "$scratch/configs/stage1/official_corrected.yaml" \
  --config "$scratch/configs/stage1/random_corrected.yaml" \
  --original-dir "$scratch/stage1/results/original_us8k" \
  --output-dir "$scratch/rebuilt-stage1"

python e8.py evaluate-transfer source \
  --config "$scratch/configs/transfer_esc50.yaml" \
  --output-dir "$scratch/rebuilt-stage2"

python e8.py evaluate-transfer target \
  --config "$scratch/configs/transfer_esc50.yaml" \
  --output-dir "$scratch/rebuilt-stage3"

for stage in stage1 stage2 stage3; do
  for file in "$scratch/rebuilt-$stage/"*; do
    cmp "$file" "results/$stage/${file##*/}"
  done
done
echo "Опубликованные сводки совпали с пересобранными. Файлы: $scratch"
)
```
