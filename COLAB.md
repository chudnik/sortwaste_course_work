# Запуск benchmark в Google Colab

Полный benchmark: 4 стратегии × 3 seed × 7 раундов × 100 эпох. Для `batch=64`
нужен GPU с 16 GiB VRAM и более (T4, L4, A100); на RTX 3070 8 GiB протокол
завершается `CUDA out of memory`. Менять `batch`, `imgsz`, `epochs` нельзя.

## Что загрузить в Google Drive

Архивы уже собраны локально в
`datasets/datasets/nhichu/dataset-sortwaste/versions/1/dist/kaggle/sortwaste/`:

- `albench-code.zip` и `albench-code-manifest.json`;
- `sortwaste-data-01.zip` … `sortwaste-data-06.zip` (около 11 ГБ суммарно);
- `sortwaste-data-manifest.json`.

Создайте в Google Drive папку `MyDrive/sortwaste/colab/` и загрузите в неё все
перечисленные файлы. Дополнительно загрузите в Drive этот notebook из
`colab/sortwaste_al.ipynb`.

Если тариф Google Drive не вмещает 11 ГБ архивов, их можно положить в другое
облако или на внешний диск и скачивать в Colab по прямым ссылкам; главное —
положить в `MyDrive/sortwaste/colab/` файлы с теми же именами до запуска
notebook.

## Запуск

1. Откройте `colab/sortwaste_al.ipynb` в Colab.
2. В меню **Runtime → Change runtime type** выберите GPU (T4 достаточно).
3. Выполняйте ячейки сверху вниз:
   - монтирование Drive и распаковка архивов;
   - проверка manifest и версий PyTorch/Ultralytics/SciPy;
   - preflight seed 13;
   - полный цикл `06_run_al.py`;
   - итоговый отчёт `07_al_report.py`.
4. Прогресс автоматически сохраняется в `MyDrive/sortwaste/results/` каждые
   30 секунд во время обучения, а также после preflight и после завершения
   цикла. В Drive копируются `state/`, `splits/`, `reports/`, `logs/` и
   небольшие файлы обучения из `runs/` (`results.csv`, `args.yaml`,
   provenance, confusion). Тяжёлые веса `.pt` не копируются: для продолжения
   и итогового отчёта они не нужны.

## Как сохранить прогресс прямо сейчас

Если сессия ещё открыта и вы хотите сразу сохранить то, что уже есть в
`/content/sortwaste`, выполните в Colab отдельную ячейку:

```python
save_progress()
print('Сохранено в', RESULT_DIR)
print(progress_summary())
```

Она скопирует текущие `state/`, `splits/`, `reports/`, `logs/` и метаданные
обучений в Google Drive. Ячейка не прерывает обучение и не требует ждать
завершения раунда. Если обучение ещё не начиналось, она просто сообщит, что
`results.csv` ещё не создан.

Безопаснее всего держать обучение в отдельной фоновой ячейке или не закрывать
браузер Colab; автосохранение происходит раз в 30 секунд. При обрыве связи
частично записанный текущий раунд может не попасть в Drive, но все уже
завершённые раунды будут сохранены.

## Если сессия Colab оборвалась

Один сеанс Colab обычно ограничен несколькими часами, поэтому полный цикл
может потребовать нескольких запусков. Состояние сохраняется после каждого
раунда. При новом запуске:

1. убедитесь, что `MyDrive/sortwaste/results/` содержит сохранённые
   `state/`, `splits/`, `reports/` и при необходимости `runs/`;
2. в ячейке с `RESUME = False` установите `RESUME = True`;
3. выполните ячейки заново: уже завершённые раунды будут пропущены по
   сохранённому state и fingerprint, а обучение продолжится со следующего.

Быстрее всего запускать все 4 стратегии за один сеанс на одной T4; при
необходимости можно разделить работу по стратегиям или seed, меняя
`ONLY_STRATEGIES`/`ONLY_SEEDS` в копии конфигурации, но протокол не меняется.
После получения результатов пришлите `reports/sortwaste/fresh_terminal_100e_close0_entropy_v1/al/`
или содержимое `MyDrive/sortwaste/results/` — таблицы и графики AUBC будут
добавлены в курсовую.
