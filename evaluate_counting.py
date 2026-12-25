"""Эталон пересечений по авторским рамкам и оценка журналов подсчёта."""
import argparse
import csv
import json
import math
from pathlib import Path

from src.counting import LineCounter

CLASSES = ['PET', 'HDPE', 'MixedSoftPlastic', 'ECAL', 'Metal', 'Cardboard',
           'MixedRigidPlastic', 'PETOil']


def read_manifest(path, limit):
    with Path(path).open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))[:limit]
    return rows


def read_yolo_labels(labels_dir, source_file):
    path = Path(labels_dir) / (Path(source_file).stem + '.txt')
    boxes = []
    for line in path.read_text(encoding='utf-8').splitlines():
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(f'Ожидалось 5 значений в {path}: {line!r}')
        cls, x, y, w, h = int(values[0]), *map(float, values[1:])
        if not 0 <= cls < len(CLASSES):
            raise ValueError(f'Неизвестный класс {cls} в {path}')
        boxes.append((cls, x, y, w, h))
    return boxes


def iou(a, b):
    _, x1, y1, w1, h1 = a
    _, x2, y2, w2, h2 = b
    ix = max(0.0, min(x1 + w1 / 2, x2 + w2 / 2)
             - max(x1 - w1 / 2, x2 - w2 / 2))
    iy = max(0.0, min(y1 + h1 / 2, y2 + h2 / 2)
             - max(y1 - h1 / 2, y2 - h2 / 2))
    inter = ix * iy
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def build_reference(frames, *, max_center_step=0.12, min_iou=0.10,
                    position=0.5, margin=0.02):
    """Связать рамки авторской разметки в треки и найти пересечения линии."""
    tracks = []
    next_id = 0
    for frame_no, boxes in enumerate(frames, 1):
        previous = [t for t in tracks if t['last_frame'] == frame_no - 1]
        pairs = []
        for box_index, box in enumerate(boxes):
            for track_index, track in enumerate(previous):
                old = track['last_box']
                if old[0] != box[0]:
                    continue
                distance = math.hypot(old[1] - box[1], old[2] - box[2])
                overlap = iou(old, box)
                if distance <= max_center_step or overlap >= min_iou:
                    pairs.append((distance - 0.05 * overlap, box_index,
                                  track_index))
        pairs.sort()
        used_boxes, used_tracks = set(), set()
        for _, box_index, track_index in pairs:
            if box_index in used_boxes or track_index in used_tracks:
                continue
            used_boxes.add(box_index)
            used_tracks.add(track_index)
            track = previous[track_index]
            track['boxes'].append((frame_no, boxes[box_index]))
            track['last_box'] = boxes[box_index]
            track['last_frame'] = frame_no
        for box_index, box in enumerate(boxes):
            if box_index in used_boxes:
                continue
            next_id += 1
            tracks.append({'id': next_id, 'boxes': [(frame_no, box)],
                           'last_box': box, 'last_frame': frame_no})

    events = []
    for track in tracks:
        counter = LineCounter(axis='x', position=position, direction=-1,
                              margin=margin)
        for frame_no, box in track['boxes']:
            event = counter.update(track['id'], box[0], box[1], box[2])
            if event is not None:
                events.append({
                    'frame': frame_no,
                    'time_s': round((frame_no - 1) / 5.0, 6),
                    'gt_track_id': track['id'],
                    'class_name': CLASSES[event.class_id],
                    'x': round(event.x, 6),
                    'y': round(event.y, 6),
                })
                break
    events.sort(key=lambda e: (e['frame'], e['y'], e['x']))
    return events


def load_csv_events(path, max_frame=None):
    with Path(path).open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    events = []
    for row in rows:
        if 'x' not in row or 'y' not in row:
            raise ValueError(
                'В журнале событий нет координат x/y. Пересоздайте его '
                'текущей версией src/video.py.')
        frame = int(row['frame'])
        if max_frame is not None and frame > max_frame:
            continue
        events.append({
            'frame': frame,
            'time_s': float(row.get('time_s') or 0),
            'class_name': row['class_name'],
            'x': float(row['x']),
            'y': float(row['y']),
        })
    return events


def load_manual_report(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return data, data['manual_events']


def match_events(candidates, reference, *, max_frame_gap=2,
                 max_distance=0.06):
    """Однозначное жадное сопоставление событий с эталоном."""
    pairs = []
    for i, candidate in enumerate(candidates):
        for j, expected in enumerate(reference):
            gap = abs(candidate['frame'] - expected['frame'])
            if gap > max_frame_gap:
                continue
            distance = math.hypot(candidate['x'] - expected['x'],
                                  candidate['y'] - expected['y'])
            if distance <= max_distance:
                pairs.append((distance, gap, i, j))
    pairs.sort()
    used_candidates, used_reference, matched = set(), set(), []
    for distance, gap, i, j in pairs:
        if i in used_candidates or j in used_reference:
            continue
        used_candidates.add(i)
        used_reference.add(j)
        matched.append((i, j))
    matched.sort()
    return matched


def evaluate(candidates, reference, *, max_frame_gap=2, max_distance=0.06):
    matched = match_events(candidates, reference,
                           max_frame_gap=max_frame_gap,
                           max_distance=max_distance)
    tp = len(matched)
    fp = len(candidates) - tp
    fn = len(reference) - tp
    precision = tp / len(candidates) if candidates else 0.0
    recall = tp / len(reference) if reference else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    known = 0
    correct_class = 0
    for i, j in matched:
        predicted = candidates[i].get('class_name')
        if predicted and predicted not in ('Неизвестно', 'unknown'):
            known += 1
            if predicted == reference[j]['class_name']:
                correct_class += 1
    return {
        'tp': tp, 'fp': fp, 'fn': fn,
        'precision': precision, 'recall': recall, 'f1': f1,
        'class_accuracy': (correct_class / known) if known else None,
        'classified_matches': known,
        'correct_classes': correct_class,
        'max_frame_gap': max_frame_gap,
        'max_distance': max_distance,
    }


def write_csv(path, events):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['frame', 'time_s', 'gt_track_id', 'class_name', 'x', 'y']
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(events)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path,
                   default=Path('videos/sortwaste_val.csv'))
    p.add_argument('--labels', type=Path, required=True,
                   help='папка val/labels официального датасета')
    p.add_argument('--frames', type=int, default=50)
    p.add_argument('--manual', type=Path,
                   default=Path('manual_count_report.json'))
    p.add_argument('--automatic', type=Path,
                   default=Path('reports/video_test_yolo11s/events.csv'))
    p.add_argument('--reference-out', type=Path,
                   default=Path('reports/counting_reference_50.csv'))
    p.add_argument('--report-out', type=Path,
                   default=Path('reports/counting_evaluation.json'))
    a = p.parse_args()
    rows = read_manifest(a.manifest, a.frames)
    frames = [read_yolo_labels(a.labels, row['source_file']) for row in rows]
    reference = build_reference(frames)
    write_csv(a.reference_out, reference)
    result = {
        'frames': len(rows),
        'reference_events': len(reference),
        'reference_classes': {
            name: sum(e['class_name'] == name for e in reference)
            for name in CLASSES
        },
        'reference_file': str(a.reference_out),
    }
    if a.manual.is_file():
        manual_data, manual_events = load_manual_report(a.manual)
        unique = []
        seen = set()
        for event in manual_events:
            key = (event['frame'], event['x'], event['y'])
            if key not in seen:
                seen.add(key)
                unique.append(event)
        result['manual_raw_events'] = len(manual_events)
        result['manual_unique_events'] = len(unique)
        result['manual_duplicates'] = len(manual_events) - len(unique)
        result['manual'] = evaluate(unique, reference)
        result['manual_sensitivity'] = [
            {'max_frame_gap': gap, 'max_distance': distance,
             **evaluate(unique, reference, max_frame_gap=gap,
                        max_distance=distance)}
            for gap, distance in [(0, 0.05), (1, 0.05), (2, 0.06), (2, 0.08)]
        ]
        result['manual_given_automatic_total'] = manual_data.get(
            'automatic_total')
    if a.automatic.is_file():
        automatic = load_csv_events(a.automatic, max_frame=len(rows))
        result['automatic_events'] = len(automatic)
        result['automatic'] = evaluate(automatic, reference)
        result['automatic_sensitivity'] = [
            {'max_frame_gap': gap, 'max_distance': distance,
             **evaluate(automatic, reference, max_frame_gap=gap,
                        max_distance=distance)}
            for gap, distance in [(0, 0.05), (1, 0.05), (2, 0.06), (2, 0.08)]
        ]
        result['automatic_classes'] = {
            name: sum(e['class_name'] == name for e in automatic)
            for name in CLASSES
        }
    a.report_out.parent.mkdir(parents=True, exist_ok=True)
    a.report_out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                            encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
