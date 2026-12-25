import argparse
import csv
import json
from pathlib import Path
from ultralytics import YOLO

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Итоговая оценка детектора на test')
    p.add_argument('--weights', required=True)
    p.add_argument('--data', default='data/sortwaste/data.yaml')
    p.add_argument('--device', default='0')
    p.add_argument('--batch', type=int, default=4)
    a = p.parse_args()
    m = YOLO(a.weights)
    r = m.val(data=str(Path(a.data).resolve()), split='test', imgsz=640, batch=a.batch,
              device=a.device, workers=2, plots=True, max_det=300,
              project=str(Path('runs/test').resolve()), name='evaluation')
    out = Path(r.save_dir)
    summary = {'precision':float(r.box.mp),'recall':float(r.box.mr),'mAP50':float(r.box.map50),'mAP50_95':float(r.box.map),'speed_ms':{k:float(v) for k,v in r.speed.items()}}
    (out/'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (out/'per_class.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['id','class','precision','recall','AP50','AP50_95'])
        for j, cls in enumerate(r.box.ap_class_index):
            w.writerow([int(cls),m.names[int(cls)],*map(float,r.box.class_result(j))])
    print(json.dumps(summary, indent=2)); print(out)
