"""Обработка видео конвейера и журнал программной сортировки."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import cv2

from src.counting import LineCounter

CLASSES = ['PET', 'HDPE', 'MixedSoftPlastic', 'ECAL', 'Metal', 'Cardboard',
           'MixedRigidPlastic', 'PETOil']


def process_video(model, source, output, *, axis='y', position=0.5,
                  direction=1, margin=0.02, conf=0.15, device='cpu',
                  max_frames=0, tracker="bytetrack.yaml"):
    """Один запуск — один видеофайл, новый трекер и новые счётчики."""
    source, output = Path(source), Path(output)
    if not source.is_file():
        raise FileNotFoundError(source)
    names = model.names
    if [names[i] for i in range(len(names))] != CLASSES:
        raise ValueError('Ожидается модель SortWaste с восемью классами в исходном порядке')
    if not 0 < conf <= 1 or max_frames < 0:
        raise ValueError('Проверьте conf и max_frames')
    counter = LineCounter(axis=axis, position=position, direction=direction, margin=margin)
    output.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(source))
    writer = None
    frame_no = 0
    observations = Counter()
    start = perf_counter()
    try:
        if not cap.isOpened():
            raise RuntimeError(f'Не удалось открыть видео: {source}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError('Не удалось определить FPS исходного видео')
        with (output / 'events.csv').open('w', encoding='utf-8', newline='') as f:
            log = csv.writer(f)
            log.writerow(['frame', 'time_s', 'track_id', 'class_id', 'class_name', 'bin_id', 'x', 'y'])
            while not max_frames or frame_no < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                if writer is None:
                    writer = cv2.VideoWriter(str(output / 'annotated.mp4'),
                                             cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError('Не удалось создать MP4; проверьте кодеки OpenCV')
                result = model.track(frame, persist=True, tracker=str(tracker),
                                     conf=conf, iou=0.7, imgsz=640, device=device,
                                     verbose=False)[0]
                annotated = frame.copy()
                boxes = result.boxes
                if boxes is not None and boxes.id is not None:
                    for xyxy, track_id, cls in zip(boxes.xyxy.cpu().tolist(),
                                                  boxes.id.int().cpu().tolist(),
                                                  boxes.cls.int().cpu().tolist()):
                        x1, y1, x2, y2 = xyxy
                        x = max(0., min(1., (x1 + x2) / (2 * w)))
                        y = max(0., min(1., (y1 + y2) / (2 * h)))
                        observations[track_id] += 1
                        event = counter.update(track_id, cls, x, y)
                        if event is not None:
                            log.writerow([frame_no + 1, round(frame_no / fps, 6),
                                          event.track_id, event.class_id,
                                          CLASSES[event.class_id], event.bin_id,
                                          round(event.x, 6), round(event.y, 6)])
                        stable = counter.display_class(track_id, cls)
                        counted = counter.is_counted(track_id)
                        color = (60, 200, 60) if counted else (220, 170, 40)
                        a1 = (max(0, min(w-1, int(x1))), max(0, min(h-1, int(y1))))
                        b1 = (max(0, min(w-1, int(x2))), max(0, min(h-1, int(y2))))
                        cv2.rectangle(annotated, a1, b1, color, 2)
                        text = f'{CLASSES[stable]} #{track_id}' + (' COUNTED' if counted else '')
                        cv2.putText(annotated, text, (a1[0], max(12, a1[1]-4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
                        cv2.circle(annotated, (round(x*(w-1)), round(y*(h-1))), 3, color, -1)
                p = round(position * (w - 1 if axis == 'x' else h - 1))
                a, b = ((p, 0), (p, h - 1)) if axis == 'x' else ((0, p), (w - 1, p))
                cv2.line(annotated, a, b, (0, 0, 255), 2)
                cv2.putText(annotated, f'Total: {counter.total}', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
                writer.write(annotated)
                frame_no += 1
                if frame_no % 100 == 0:
                    print(f'Кадров: {frame_no}; подсчитано: {counter.total}', flush=True)
        if frame_no == 0:
            raise RuntimeError('Видео не содержит читаемых кадров')
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    elapsed = perf_counter() - start
    summary = {'source': str(source.resolve()), 'frames': frame_no, 'source_fps': fps,
               'processing_seconds': round(elapsed, 3), 'processing_fps': round(frame_no / elapsed, 3),
               'axis': axis, 'position': position, 'direction': direction, 'margin': margin,
               'confidence': conf, 'device': device, 'total': counter.total,
               'tracker': str(tracker), 'unique_track_ids': len(observations),
               'single_frame_ids': sum(n == 1 for n in observations.values()),
               'mean_observations_per_id': round(sum(observations.values()) / max(1, len(observations)), 3),
               'counts': {name: counter.counts[i] for i, name in enumerate(CLASSES)}}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Новая папка результатов')
    parser.add_argument('--axis', choices=['x', 'y'], default='y')
    parser.add_argument('--position', type=float, default=.5)
    parser.add_argument('--direction', type=int, choices=[-1, 1], default=1)
    parser.add_argument('--margin', type=float, default=.02)
    parser.add_argument('--conf', type=float, default=.15)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--tracker', default='bytetrack.yaml')
    parser.add_argument('--max-frames', type=int, default=0, help='0 — всё видео')
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f'Файл весов не найден: {args.weights}')
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    summary = process_video(model, args.source, args.output, axis=args.axis,
                            position=args.position, direction=args.direction,
                            margin=args.margin, conf=args.conf, device=args.device,
                            max_frames=args.max_frames, tracker=args.tracker)
    summary['weights'] = str(args.weights.resolve())
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
