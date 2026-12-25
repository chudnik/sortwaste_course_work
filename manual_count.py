"""Создание автономной HTML-страницы для ручной проверки пересечений SortWaste."""
import argparse
import base64
import csv
import json
from collections import Counter
from pathlib import Path
import cv2

CLASSES = ['PET','HDPE','MixedSoftPlastic','ECAL','Metal','Cardboard','MixedRigidPlastic','PETOil']


def collect(video, events, limit):
    if limit < 2:
        raise ValueError('Нужно не менее двух кадров')
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        if not cap.isOpened():
            raise ValueError(f'Не удалось открыть {video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps > 0:
            raise ValueError('Не удалось определить FPS')
        for _ in range(limit):
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w > 1280:
                frame = cv2.resize(frame, (1280, round(h*1280/w)), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError('Ошибка кодирования кадра')
            frames.append('data:image/jpeg;base64,'+base64.b64encode(encoded).decode('ascii'))
    finally:
        cap.release()
    if len(frames) != limit:
        raise ValueError(f'Ожидалось {limit} кадров, прочитано {len(frames)}')
    counts = Counter()
    seen = set()
    with Path(events).open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            frame = int(row['frame'])
            if 1 <= frame <= len(frames):
                track = row['track_id']
                if track in seen:
                    raise ValueError(f'Повтор ID в журнале: {track}')
                seen.add(track)
                name = row['class_name']
                if name not in CLASSES:
                    raise ValueError(f'Неизвестный класс: {name}')
                counts[name] += 1
    return {'frames':frames,'fps':fps,'source':Path(video).name,'classes':CLASSES,
            'predicted':{c:counts[c] for c in CLASSES}, 'events':str(events)}


HTML = r'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>SortWaste — контрольный подсчёт</title>
<style>body{font:16px system-ui,sans-serif;background:#15191f;color:#eee;margin:20px auto;max-width:1280px;padding:0 12px}h1{font-size:24px}button,select{font:inherit;padding:9px;margin:3px;background:#283341;color:#fff;border:1px solid #627384;border-radius:6px}button:disabled{opacity:.45}canvas{display:block;width:100%;height:auto;background:#111;cursor:crosshair}#status{font-weight:bold}p{line-height:1.5}pre{white-space:pre-wrap} .controls{display:flex;align-items:center;flex-wrap:wrap;gap:8px}input{width:180px}</style>
<h1>SortWaste — ручной контроль</h1><p>Движение справа налево. Отмечайте изделие один раз, когда его центр впервые оказался левее левой пунктирной линии (48% ширины), если ранее он был правее правой (52%). Между этими границами счётчик не срабатывает. Изделия, уже находившиеся слева в первом кадре, не учитывайте. Класс можно оставить неизвестным.</p>
<div class="controls"><button id="prev">← Назад</button><button id="next">Вперёд →</button><input id="seek" type="range" min="1" value="1"><span id="status"></span><label>Класс <select id="class"></select></label><button id="undo">Отменить отметку</button></div>
<canvas id="view"></canvas><p id="total"></p><p>Кликните по центру изделия на нужном кадре. Стрелки на клавиатуре переключают кадры. Если ошиблись, отмените последнюю отметку. Не обновляйте страницу до сохранения.</p><button id="finish">Завершить и сравнить</button><button id="save" disabled>Скачать протокол JSON</button><pre id="result"></pre>
<script>
const data=__DATA__;
const $=id=>document.getElementById(id); const canvas=$('view'), ctx=canvas.getContext('2d');
let index=0, marks=[], revision=0, ready=false, finished=false;
const select=$('class'); for(const name of ['Неизвестно',...data.classes]) {const opt=document.createElement('option');opt.textContent=name;select.append(opt)}
$('seek').max=data.frames.length;
function display(){const token=++revision;ready=false;const im=new Image();im.onload=()=>{if(token!==revision)return;canvas.width=im.width;canvas.height=im.height;ctx.drawImage(im,0,0);for(const [x,color,dash] of [[.48,'#ffc857',[7,5]],[.50,'#ff4242',[]],[.52,'#ffc857',[7,5]]]){ctx.beginPath();ctx.setLineDash(dash);ctx.strokeStyle=color;ctx.lineWidth=2;ctx.moveTo(x*canvas.width,0);ctx.lineTo(x*canvas.width,canvas.height);ctx.stroke()}ctx.setLineDash([]);for(const m of marks.filter(m=>m.frame===index+1)){const x=m.x*canvas.width,y=m.y*canvas.height;ctx.strokeStyle='#00ffb0';ctx.lineWidth=3;ctx.beginPath();ctx.arc(x,y,9,0,Math.PI*2);ctx.stroke();ctx.fillStyle='#00ffb0';ctx.font='bold 14px sans-serif';ctx.fillText(String(m.id),x+12,y-8)}ready=true};im.src=data.frames[index];$('seek').value=index+1;$('status').textContent=`Кадр ${index+1} / ${data.frames.length} · ${ (index/data.fps).toFixed(1)} с`;$('total').textContent=`Отмечено вручную: ${marks.length}`;$('prev').disabled=index===0;$('next').disabled=index===data.frames.length-1;$('undo').disabled=finished||!marks.length;}
function step(n){index=Math.max(0,Math.min(data.frames.length-1,n));display()}
$('prev').onclick=()=>step(index-1);$('next').onclick=()=>step(index+1);$('seek').oninput=e=>step(Number(e.target.value)-1);
document.addEventListener('keydown',e=>{if(['SELECT','INPUT','BUTTON'].includes(document.activeElement.tagName))return;if(e.key==='ArrowRight'||e.key==='ArrowLeft'){e.preventDefault();step(index+(e.key==='ArrowRight'?1:-1))}});
canvas.onclick=e=>{if(!ready||finished||index===0)return;const r=canvas.getBoundingClientRect();const x=(e.clientX-r.left)/r.width,y=(e.clientY-r.top)/r.height;if(x<0||x>=.48||y<0||y>1){$('total').textContent='Отметка должна быть левее левой пунктирной линии.';return}marks.push({id:marks.length+1,frame:index+1,time_s:index/data.fps,x,y,class_name:select.value});display()};
$('undo').onclick=()=>{if(!finished&&marks.length){const m=marks.pop();step(m.frame-1)}};
function report(){const manual=Object.fromEntries([...data.classes,'Неизвестно'].map(c=>[c,0]));for(const m of marks)manual[m.class_name]++;const pred=Object.values(data.predicted).reduce((a,b)=>a+b,0);return {source:data.source,first_frame:1,last_frame:data.frames.length,fps:data.fps,axis:'x',direction:-1,position:.5,margin:.02,manual_total:marks.length,automatic_total:pred,absolute_error:Math.abs(pred-marks.length),relative_error_percent:marks.length?100*Math.abs(pred-marks.length)/marks.length:null,manual_counts:manual,automatic_counts:data.predicted,automatic_events_file:data.events,manual_events:marks}}
$('finish').onclick=()=>{if(finished)return;if(!confirm('Подсчёт завершён? После открытия результата отметки будут заблокированы.'))return;finished=true;const r=report();$('result').textContent=`Ручной подсчёт: ${r.manual_total}\nПрограмма: ${r.automatic_total}\nАбсолютная ошибка: ${r.absolute_error}\nОтносительная ошибка: ${r.relative_error_percent===null?'не определена':r.relative_error_percent.toFixed(2)+'%'}\n\nПо классам (ручной / программа):\n`+data.classes.map(c=>`${c}: ${r.manual_counts[c]} / ${r.automatic_counts[c]}`).join('\n')+`\nНеизвестный класс: ${r.manual_counts['Неизвестно']}\nСовпадение общего числа не доказывает правильность отдельных событий.`;$('save').disabled=false;$('finish').disabled=true;display()};
$('save').onclick=()=>{const blob=new Blob([JSON.stringify(report(),null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='manual_count_report.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
display();</script></html>'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, default=Path('videos/sortwaste_val.mp4'))
    p.add_argument('--events', type=Path, default=Path('reports/video_test_yolo11s/events.csv'))
    p.add_argument('--frames', type=int, default=50)
    p.add_argument('--output', type=Path, default=Path('reports/manual_count.html'))
    a = p.parse_args()
    data = collect(a.video, a.events, a.frames)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c')
    a.output.write_text(HTML.replace('__DATA__', payload), encoding='utf-8')
    print(f'Создано: {a.output} | кадров: {len(data["frames"])} | FPS: {data["fps"]}')

if __name__ == '__main__':
    main()
