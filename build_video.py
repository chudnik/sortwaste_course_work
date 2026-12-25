"""Сборка непрерывного видеоклипа SortWaste из размеченных кадров."""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
import cv2
import yaml


def sequences(folder):
    groups = defaultdict(list)
    for p in folder.iterdir():
        if p.suffix.lower() not in {'.png', '.jpg', '.jpeg'}:
            continue
        m = re.fullmatch(r'(\d+)_(\d+)_(\d+)', p.stem)
        if m is None:
            raise ValueError(f'Неизвестный формат имени: {p.name}')
        recording, index, rate = m.groups()
        groups[recording, rate].append((int(index), p))
    runs = []
    for key, items in sorted(groups.items()):
        current = []
        for index, p in sorted(items):
            if current and index == current[-1][0]:
                raise ValueError(f'Повтор номера кадра: {p.name}')
            if current and index != current[-1][0] + 1:
                runs.append((key, current))
                current = []
            current.append((index, p))
        if current:
            runs.append((key, current))
    return sorted(runs, key=lambda run: -len(run[1]))


def build(folder, output, fps=5):
    runs = sequences(folder)
    if not runs or len(runs[0][1]) < 2:
        raise ValueError('Нет последовательности из двух соседних кадров')
    key, items = runs[0]
    print('Непрерывных последовательностей:', len(runs))
    print('Выбрано:', items[0][1].name, '—', items[-1][1].name)
    print('Кадров:', len(items), '| FPS:', fps, '| Длительность, с:', len(items)/fps)
    manifest = output.with_suffix('.csv')
    if output.exists() or manifest.exists():
        raise FileExistsError('Выходной файл уже существует; укажите другое имя')
    output.parent.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(str(items[0][1]))
    if first is None:
        raise ValueError('Не удалось прочитать первый кадр')
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    try:
        if not writer.isOpened():
            raise RuntimeError('Не удалось открыть MP4-кодек')
        for _, p in items:
            frame = cv2.imread(str(p))
            if frame is None or frame.shape[:2] != (h, w):
                raise ValueError(f'Ошибка чтения или размера: {p.name}')
            writer.write(frame)
    except Exception:
        writer.release()
        output.unlink(missing_ok=True)
        raise
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(output))
    try:
        actual = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or actual != len(items):
            raise RuntimeError(f'Проверка MP4: ожидалось {len(items)}, получено {actual}')
    finally:
        cap.release()
    with manifest.open('w', newline='', encoding='utf-8') as f:
        log = csv.writer(f)
        log.writerow(['video_frame', 'time_s', 'source_index', 'source_file'])
        for i, (index, p) in enumerate(items):
            log.writerow([i+1, i/fps, index, p.name])
    print('Видео:', output)
    print('Список кадров:', manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('sortwaste.yaml'))
    parser.add_argument('--split', choices=['train','val','test'], default='val')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = yaml.safe_load(args.data.read_text())
    root = Path(data['path'])
    if not root.is_absolute():
        root = args.data.resolve().parent / root
    build(root / data[args.split], args.output)


if __name__ == '__main__':
    main()
