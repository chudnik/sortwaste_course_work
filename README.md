# SortWaste — автоматический подсчёт и сортировка изделий на конвейере

- [Пояснительная записка (PDF)](reports/coursework.pdf)
- [Презентация (PDF)](reports/presentation/presentation.pdf)
- [Комплект для запуска](dist/sortwaste_coursework_min.zip): `KAK_ZAPUSTIT.md`, код, обученные веса YOLO11s и видео для проверки на CPU.

Прототип обнаруживает изделия, отслеживает пересечение контрольной линии и назначает контейнер по классу. Управление физическим оборудованием не реализовано. Полный датасет SortWaste в репозиторий не включён; он нужен для переобучения, но не для демонстрационного запуска.

## Исходные инструкции по пробному обучению

Python 3.11, YOLO11n, PyTorch CUDA. Скрипты запускаются из папки проекта.

1. Установите Python 3.11, создайте виртуальное окружение и активируйте его. Установите CUDA-сборку PyTorch и torchvision по инструкции https://pytorch.org/get-started/locally/ (выберите свою ОС и версию CUDA, поддерживаемую драйвером NVIDIA).
2. `python -m pip install -r requirements.txt`
3. `python check_env.py`
4. Скачайте Dataset (Split) Train/Val/Test с https://sortwaste.di.ubi.pt/ и распакуйте в отдельную папку, например `raw`. Не меняйте разбиение авторов. В архиве нужны изображения и YOLO TXT. Скрипт проверяет точное соответствие официальной статистике и не угадывает порядок классов. Если структура или числа отличаются, пришлите вывод скрипта и дерево папок; не исправляйте метки вручную.
5. `python prepare.py --source raw`
6. Пробный запуск: `python train.py --epochs 1 --batch 8 --name smoke`
7. Основной запуск: `python train.py --epochs 50 --batch 8 --name yolo11n_50`
   При нехватке VRAM уменьшите batch до 4, затем до 2. Для продолжения прерванного запуска используйте `python train.py --resume runs/train/yolo11n_50/weights/last.pt` (проверьте фактическое имя папки).
8. `python evaluate.py --weights runs/train/yolo11n_50/weights/best.pt` (проверьте фактический путь).

Сохраните results.csv, args.yaml, графики, confusion_matrix.png, weights/best.pt и результаты тестирования. Не используйте test для подбора параметров.

В компактный архив включены обученные веса YOLO11s, но не полный датасет. Порядок классов определяется по совпадению трёх официальных чисел объектов для каждого класса. При несовпадении скрипт останавливается. Подготовка данных копирует изображения и требует свободного места. Скрипты обучения и оценки требуют установленного Ultralytics и фактического датасета.

Источник: Inácio S., Proença H., Neves J. C. SortWaste: A Densely Annotated Dataset for Object Detection in Industrial Waste Sorting. 2026. https://arxiv.org/abs/2601.02299
