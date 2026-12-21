# Карта файлов прогона

Для новых запусков `e8.py run --run-root runs/e8-run`:

```text
runs/e8-run/
├── manifest.json
├── code/
├── code.zip
├── stage1/{workers,combined}/
├── stage2/{workers,combined}/
├── stage3/{workers,combined}/
├── worker-logs/
├── workspaces/
└── releases/
```

Каталоги этапов появляются по мере запуска. `manifest.json` фиксирует SHA-256 пакета кода, конфигов и требований, пути к интерпретаторам, выбранные этапы и число workers. Индивидуальные сведения о среде сохраняются в `environment/` у каждого worker.

| Ищу | Где смотреть |
|---|---|
| Готовую таблицу или график | [`results/`](../results/README.md) |
| Лог worker | `worker-logs/stageN/worker_XX.log` |
| Прогресс и номер задания | `stageN/workers/worker_XX/state.json` |
| Лог задания и чекпоинт | `stageN/workers/worker_XX/results/<задание>/output.log` и `resume.pt`. Original сохраняет завершённые фолды |
| Веса для Stage 3 | `stage2/combined/archives/` и `stage2/combined/state.json`. Контрольная сумма релиза лежит рядом с ZIP в `releases/` |
| Релизы с таблицами и предсказаниями | `releases/`. Старые локальные релизы перечислены в [указателе результатов](../results/README.md#источники-и-версии) |
| Один проверочный фолд | При запуске с `--protocol --repeat --fold` лог лежит в `stage1/`, а выход обучения — в `stage1/single-fold/artifacts/`. Используйте отдельный `--run-root` |
| ZIP кода для Colab | `dist/e8-colab-code.zip`. Архив прежнего transfer на Vast — `dist/e8-transfer-audited-code.zip` |

Например, первый фолд full на Stage 3 находится по относительному пути `transfer_target/full/repeat_00/fold_01` внутри результатов задания.

## Прежние команды и каталоги

| Этап | Новый выбор этапа | Прежний запуск | Прежняя раскладка координатора |
|---|---|---|---|
| Stage 1 | `run --stage 1` | `pipeline --stage all`, затем `aggregate` | `core/{workers,combined}/` |
| Stage 2 | `run --stage 2` | `transfer-pipeline --stage source` | `transfer/source/{workers,combined}/` |
| Stage 3 | `run --stage 3` | `transfer-pipeline --stage target` | `transfer/target/{workers,combined}/` |

Во всех примерах команды передаются через `python e8.py`. Продолжайте старые прогоны командой и со снимком кода, с которыми они начались. Новая команда использует собственный каталог и не переносит старые состояния. Для прежних workers и Colab остаются исходные `--check` и `--aggregate`. Подробнее о старых прогонах см. [инструкцию Vast](vast.md#перенос-и-продолжение-старых-прогонов).
