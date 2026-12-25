"""Подготовка официального YOLO-разбиения без изменения состава выборок."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import math
import yaml

SPLITS = {'train': ('train', 'training'), 'val': ('val', 'valid', 'validation'), 'test': ('test', 'testing')}
EXPECTED_IMAGES = {'train': 3705, 'val': 780, 'test': 776}
# Числа объектов с официального сайта, порядок: train, val, test.
EXPECTED = {'HDPE': (16803,4972,3269), 'ECAL': (13649,2552,3026), 'PET': (11976,2108,2722),
            'Mixed Soft Plastic': (9077,1443,1817), 'Mixed Rigid Plastic': (7066,1120,1230),
            'Cardboard': (1524,425,207), 'Metal': (945,277,215), 'PET Oil': (802,168,132)}
IMAGE_EXT = {'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}

def split_for(path):
    parts = {p.lower() for p in path.parts[:-1]}
    matches = [s for s, aliases in SPLITS.items() if parts.intersection(aliases)]
    return matches[0] if len(matches) == 1 else None

def label_counts(path):
    counts = Counter()
    for i, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, x, y, w, h = map(float, line.split())
            if not all(map(math.isfinite, (cls,x,y,w,h))) or not cls.is_integer() or not 0 <= cls < 8 or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError()
        except ValueError as exc:
            raise ValueError(f'Некорректная YOLO-разметка: {path}:{i}') from exc
        counts[int(cls)] += 1
    return counts

def infer_names(counts):
    # Не угадываем порядок классов по порядку строк в статье.
    names = {}
    for cls in range(8):
        signature = tuple(counts[s][cls] for s in SPLITS)
        candidates = [name for name, expected in EXPECTED.items() if signature == expected]
        if len(candidates) != 1:
            raise ValueError(f'ID {cls}: числа {signature} не совпадают с официальной статистикой. Проверьте версию архива и исходный YAML.')
        names[cls] = candidates[0]
    if len(set(names.values())) != 8:
        raise ValueError('Неоднозначное соответствие классов')
    return names

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path, help='Распакованный официальный архив')
    p.add_argument('--output', type=Path, default=Path('data/sortwaste'))
    args = p.parse_args()
    src, dst = args.source.resolve(), args.output.resolve()
    if not src.is_dir() or dst == src or src in dst.parents or dst in src.parents or dst.exists():
        p.error('Нужны существующий источник и новая отдельная папка назначения.')
    images = {s:{} for s in SPLITS}; labels = {s:{} for s in SPLITS}
    duplicates = []
    for path in sorted(src.rglob('*')):
        if not path.is_file(): continue
        s = split_for(path.relative_to(src))
        if s is None: continue
        ext = path.suffix.lower()
        target = images if ext in IMAGE_EXT else labels if ext == '.txt' else None
        if target is None: continue
        if path.stem in target[s]: duplicates.append(str(path))
        target[s][path.stem] = path
    if duplicates: raise ValueError('Повторяющиеся имена файлов: '+str(duplicates[:5]))
    counts = {s:Counter() for s in SPLITS}
    for s in SPLITS:
        print(s, 'images:', len(images[s]), 'txt:', len(labels[s]))
        if len(images[s]) != EXPECTED_IMAGES[s]:
            raise ValueError('Число изображений отличается от официального разбиения. Проверьте структуру архива.')
        missing = images[s].keys() - labels[s].keys()
        if missing: raise ValueError(f'{s}: отсутствуют TXT для {len(missing)} изображений: {sorted(missing)[:5]}')
        for stem in images[s]: counts[s].update(label_counts(labels[s][stem]))
    names = infer_names(counts)
    for s in SPLITS:
        for kind in ('images','labels'): (dst/kind/s).mkdir(parents=True, exist_ok=True)
        for stem, path in images[s].items():
            shutil.copy2(path, dst/'images'/s/path.name)
            shutil.copy2(labels[s][stem], dst/'labels'/s/(stem+'.txt'))
    config = {'path': str(dst), 'train':'images/train','val':'images/val','test':'images/test','names':names}
    (dst/'data.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    with (dst/'dataset_stats.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['class_id','class','train','val','test'])
        for i,name in names.items(): w.writerow([i,name,*[counts[s][i] for s in SPLITS]])
    print(json.dumps(names, ensure_ascii=False)); print('YAML:', dst/'data.yaml')

if __name__ == '__main__': main()
