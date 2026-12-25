import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Обучение детектора SortWaste')
    p.add_argument('--data', default='data/sortwaste/data.yaml')
    p.add_argument('--model', default='yolo11n.pt')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--name', default='yolo11n_50')
    p.add_argument('--resume', type=Path)
    a = p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('CUDA недоступна: выполните check_env.py')
    if a.resume:
        YOLO(str(a.resume.resolve())).train(resume=True, device=0)
    else:
        YOLO(a.model).train(data=str(Path(a.data).resolve()), epochs=a.epochs, imgsz=640,
            batch=a.batch, device=0, workers=2, cache=False, amp=True, patience=15,
            seed=42, deterministic=True, project=str(Path('runs/train').resolve()),
            name=a.name, plots=True, max_det=300)
