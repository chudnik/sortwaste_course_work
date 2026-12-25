"""Проверка передачи данных от имитатора детектора до CSV и MP4."""
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from src.video import CLASSES, process_video


class Tensor:
    def __init__(self, value): self.value = value
    def cpu(self): return self
    def int(self): return self
    def tolist(self): return self.value


class FakeModel:
    names = dict(enumerate(CLASSES))
    def __init__(self): self.i = 0
    def track(self, frame, **kwargs):
        assert kwargs['persist'] and kwargs['tracker'] == 'bytetrack.yaml'
        self.i += 1
        y = 16 if self.i == 1 else 48
        boxes = SimpleNamespace(xyxy=Tensor([[20, y-5, 30, y+5]]),
                                id=Tensor([7]), cls=Tensor([0]))
        return [SimpleNamespace(boxes=boxes, plot=lambda: frame.copy())]


class VideoTests(unittest.TestCase):
    def test_video_to_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'source.mp4'
            writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            for _ in range(3): writer.write(np.zeros((64,64,3), dtype=np.uint8))
            writer.release()
            output = root / 'result'
            result = process_video(FakeModel(), src, output)
            self.assertEqual(result['frames'], 3)
            self.assertEqual(result['total'], 1)
            self.assertEqual(result['unique_track_ids'], 1)
            self.assertEqual(result['single_frame_ids'], 0)
            self.assertEqual(result['mean_observations_per_id'], 3)
            self.assertEqual(result['counts']['PET'], 1)
            with (output / 'events.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['frame'], '2')
            self.assertEqual(rows[0]['track_id'], '7')
            self.assertEqual(rows[0]['bin_id'], '1')
            self.assertEqual(float(rows[0]['x']), 0.390625)
            self.assertEqual(float(rows[0]['y']), 0.75)
            self.assertTrue((output / 'annotated.mp4').stat().st_size > 0)
            self.assertTrue((output / 'summary.json').exists())

if __name__ == '__main__':
    unittest.main()
