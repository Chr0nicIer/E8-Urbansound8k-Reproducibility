# Опубликованные результаты E8

Средняя test accuracy по фолдам для corrected-протокола составила **79,00%** на официальном разбиении и **95,37%** на случайном. Разница составила **16,37 п.п.** В случайных фолдах 85,78% тестовых клипов имели общий источник с train по паре `(fsID, classID)`. В официальных фолдах таких пересечений не было. Это сравнение двух протоколов разбиения. Разница включает эффекты разбиения помимо пересечения записей.

Для Stage 2 опубликованы сводки девяти предобучений. Для Stage 3 проверены все 45 фолдов ESC-50. Средняя test accuracy по трём повторам составила **83,05%** для clean, **83,65%** для full и **84,38%** для random-control. [Интерпретация относительно ставок](../docs/report.md#вывод-stage-3) приведена в материалах отчёта.

## Указатель таблиц

| Что проверяется | Файлы | Пересборка |
|---|---|---|
| Original CNN10, средняя accuracy по фолдам и разброс для каждого сида | [original_summary.csv](stage1/original_summary.csv) | [Stage 1](#пересборка-из-готовых-релизов) из трёх original-отчётов |
| Corrected, метрики каждого повтора и сводка протоколов | [metrics_by_repeat.csv](stage1/metrics_by_repeat.csv), [summary.csv](stage1/summary.csv) | Stage 1 из predictions |
| Разница random − official и парные интервалы | [official_vs_random.csv](stage1/official_vs_random.csv), [official_vs_random_summary.csv](stage1/official_vs_random_summary.csv) | Stage 1 из предсказаний для совпадающих клипов |
| Сравнение выбора эпохи по test и validation | [best_on_test_comparison.csv](stage1/best_on_test_comparison.csv) | Stage 1 из original-отчётов и corrected predictions |
| Пересечения в официальных фолдах | [official_fsid_overlap.csv](stage1/official_fsid_overlap.csv) | Stage 1 из official corrected predictions |
| Точность по классам и подгруппам с пересечениями | [leakage_subgroups.csv](stage1/leakage_subgroups.csv), [random_leakage_by_class.csv](stage1/random_leakage_by_class.csv), [leakage_by_class.csv](stage1/leakage_by_class.csv) | Stage 1 из corrected predictions и столбцов аудита |
| Параметры и границы сравнения Stage 1 | [evaluation_manifest.json](stage1/evaluation_manifest.json) | Stage 1 из YAML и числа повторов |
| Девять предобучений и описание пересечений US8K с ESC-50 | [source_summary.csv](stage2/source_summary.csv), [transfer_metadata.json](stage2/transfer_metadata.json) | [Stage 2](#пересборка-из-готовых-релизов) из `run.json` и `source_manifest.json` |
| Метрики ESC-50 по повторам и общая сводка | [metrics_by_repeat.csv](stage3/metrics_by_repeat.csv), [summary.csv](stage3/summary.csv) | Stage 3 из predictions по пяти фолдам каждого повтора |
| Парные контрасты, 95% интервалы и сводка между сидами | [comparisons.csv](stage3/comparisons.csv), [comparison_summary.csv](stage3/comparison_summary.csv) | Stage 3 из совпадающих клипов внутри каждого сида |
| Протокол и границы оценок transfer | [evaluation_manifest.json](stage3/evaluation_manifest.json) | Stage 3 из transfer YAML и способа группировки |

[График Stage 1](stage1/official_vs_random.svg) построен по `summary.csv`. Он показывает среднюю test accuracy по фолдам и выборочное стандартное отклонение между тремя повторами. Его можно воспроизвести в [ноутбуке анализа](../notebooks/04_analysis.ipynb).

## Источники и версии

| Этап | Релиз и точная версия | Конфиги в репозитории |
|---|---|---|
| Stage 1 | [Метаданные ZIP](stage1/release.json). Снимок `runs/stage1-v100-fresh/code` даёт тот же отпечаток протокола, который указан в релизе. | [Original](../configs/stage1/original_us8k.yaml), [official corrected](../configs/stage1/official_corrected.yaml), [random corrected](../configs/stage1/random_corrected.yaml) |
| Stage 2 | [Метаданные ZIP](stage2/release.json). Распакованный `dist/e8-transfer-audited-code.zip` с закреплённым `original/` даёт отпечаток протокола из релиза. | [Transfer](../configs/transfer_esc50.yaml) |
| Stage 3 | [Метаданные ZIP](stage3/release.json). Тот же проверенный снимок `dist/e8-transfer-audited-code.zip`, что у Stage 2. Полные веса и чекпоинты сохранены отдельно в `../stage3_full.tar`. | [Transfer](../configs/transfer_esc50.yaml) |

По указанным путям лежат локальные рабочие копии. SHA-256 релиза позволяет проверить другой экземпляр ZIP. Конфиги по ссылкам совпадают байт в байт с конфигами в указанных снимках. Версия `original/` указана в конфигурациях и зафиксирована submodule.

## Пересборка из готовых релизов

Из корня проекта в bash с активированным **controlled** окружением выполните блок ниже. Для каждого ZIP нужны только отчёты, предсказания и метаданные, которые уже находятся в архиве. Если ZIP лежат в другом месте, подставьте их пути в первые три переменные. Блок записывает пересобранные сводки во временный каталог.

```bash
(
set -eu

stage1_zip=runs/stage1-v100-fresh/releases/stage1_core.zip
stage2_zip=runs/releases/stage2_transfer_source.zip
stage3_zip=runs/releases/stage3_transfer_target.zip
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
