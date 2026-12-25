"""Настольный интерфейс SortWaste: запуск обработки и просмотр результатов."""
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
from PySide6.QtCore import QProcess, QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QVBoxLayout, QWidget,
)
from src.video import CLASSES

ROOT = Path(__file__).resolve().parents[1]


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('SortWaste — подсчёт и сортировка изделий')
        self.resize(1120, 780)
        self.output = None
        self.cancelled = False
        self.cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read_log)
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(self.process_error)
        root = QWidget(); self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        title = QLabel('SortWaste  /  Система сортировки'); title.setObjectName('heading')
        layout.addWidget(title)
        layout.addWidget(QLabel('Детекция YOLO · отслеживание ByteTrack · виртуальные контейнеры'))
        form_box = QGroupBox('Параметры обработки'); form = QFormLayout(form_box)
        preferred = ROOT / 'runs/detect/runs/main_yolo11n/weights/best.pt'
        self.weights = QLineEdit(str(preferred) if preferred.is_file() else '')
        self.source = QLineEdit(str(ROOT / 'videos/sortwaste_val.mp4'))
        form.addRow('Веса модели', self.file_row(self.weights, 'Веса (*.pt)'))
        form.addRow('Видеозапись', self.file_row(self.source, 'Видео (*.mp4 *.avi *.mov *.mkv);;Все файлы (*)'))
        self.direction = QComboBox()
        for name, value in [('Справа налево', ('x', -1)), ('Слева направо', ('x', 1)),
                            ('Сверху вниз', ('y', 1)), ('Снизу вверх', ('y', -1))]:
            self.direction.addItem(name, value)
        self.position = self.spin(.05, .95, .5, .05)
        self.margin = self.spin(.001, .04, .02, .005, 3)
        self.conf = self.spin(.01, 1, .15, .05)
        self.device = QComboBox(); self.device.addItem('CPU', 'cpu'); self.device.addItem('NVIDIA GPU 0', '0')
        self.tracker = QComboBox(); self.tracker.addItem('ByteTrack — 5 FPS', str(ROOT/'configs/bytetrack_5fps.yaml')); self.tracker.addItem('ByteTrack — стандартный', 'bytetrack.yaml')
        opts = QWidget(); grid = QGridLayout(opts); grid.setContentsMargins(0,0,0,0)
        for i, (name, widget) in enumerate([('Направление', self.direction), ('Линия (доля кадра)', self.position), ('Допуск', self.margin), ('Уверенность', self.conf), ('Устройство', self.device), ('Трекер', self.tracker)]):
            grid.addWidget(QLabel(name), i//3*2, i%3); grid.addWidget(widget, i//3*2+1, i%3)
        form.addRow(opts); layout.addWidget(form_box)
        self.form_box = form_box
        actions = QHBoxLayout(); layout.addLayout(actions)
        self.start_button = QPushButton('Запустить обработку'); self.start_button.setObjectName('primary'); self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton('Отмена'); self.stop_button.clicked.connect(self.stop); self.stop_button.setEnabled(False)
        self.open_button = QPushButton('Папка отчёта'); self.open_button.clicked.connect(self.open_output); self.open_button.setEnabled(False)
        self.play_button = QPushButton('Воспроизвести результат'); self.play_button.clicked.connect(self.play); self.play_button.setEnabled(False)
        for b in (self.start_button,self.stop_button,self.open_button,self.play_button): actions.addWidget(b)
        self.progress = QProgressBar(); self.progress.setRange(0,1); self.progress.setValue(0); layout.addWidget(self.progress)
        self.status = QLabel('Готово к запуску'); layout.addWidget(self.status)
        center = QHBoxLayout(); layout.addLayout(center, 1)
        self.preview = QLabel('Видео появится после завершения обработки'); self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter); self.preview.setMinimumSize(460, 230); self.preview.setObjectName('preview'); center.addWidget(self.preview, 3)
        stats = QGroupBox('Статистика сортировки'); stats_layout = QVBoxLayout(stats)
        self.total = QLabel('Всего: —'); self.total.setObjectName('heading'); stats_layout.addWidget(self.total)
        self.metrics = QLabel('Скорость: —'); self.metrics.setWordWrap(True); stats_layout.addWidget(self.metrics)
        self.table = QTableWidget(8,3); self.table.setHorizontalHeaderLabels(['Класс','Контейнер','Количество']); self.table.verticalHeader().hide(); self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        for i,name in enumerate(CLASSES):
            for j,value in enumerate((name,str(i+1),'—')): self.table.setItem(i,j,QTableWidgetItem(value))
        stats_layout.addWidget(self.table); center.addWidget(stats,2)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(1000); self.log.setMaximumHeight(110); layout.addWidget(self.log)
        self.setStyleSheet('''QWidget {font-size:13px;} QLabel#heading {font-size:23px;font-weight:600;} QLabel#preview {background:#151b23;color:#cbd5e1;border-radius:6px;} QPushButton {padding:8px;} QPushButton#primary {background:#2368b0;color:white;border:0;border-radius:5px;} QGroupBox {font-weight:600;margin-top:8px;padding-top:8px;}''')

    def spin(self, lo, hi, val, step, decimals=2):
        widget = QDoubleSpinBox(); widget.setDecimals(decimals); widget.setRange(lo,hi); widget.setValue(val); widget.setSingleStep(step); return widget

    def file_row(self, field, filters):
        widget = QWidget(); layout = QHBoxLayout(widget); layout.setContentsMargins(0,0,0,0)
        button = QPushButton('Выбрать…')
        def pick():
            path,_ = QFileDialog.getOpenFileName(self,'Выберите файл',str(ROOT),filters)
            if path: field.setText(path)
        button.clicked.connect(pick); layout.addWidget(field); layout.addWidget(button); return widget

    def set_running(self, running):
        self.form_box.setEnabled(not running); self.start_button.setEnabled(not running); self.stop_button.setEnabled(running)
        self.progress.setRange(0,0 if running else 1); self.progress.setValue(0)

    def start(self):
        if self.proc.state() != QProcess.ProcessState.NotRunning: return
        weights = Path(self.weights.text()).expanduser(); source = Path(self.source.text()).expanduser()
        if not weights.is_absolute(): weights = ROOT / weights
        if not source.is_absolute(): source = ROOT / source
        if not weights.is_file() or weights.suffix.lower() != '.pt' or not source.is_file():
            QMessageBox.warning(self,'Проверка файлов','Выберите существующие веса .pt и видео.'); return
        tracker = self.tracker.currentData()
        if tracker != 'bytetrack.yaml' and not Path(tracker).is_file():
            QMessageBox.warning(self,'Трекер','Не найден configs/bytetrack_5fps.yaml. Установите обновление трекера.'); return
        axis, direction = self.direction.currentData()
        self.stop_playback(); self.preview.setText('Идёт обработка…'); self.log.clear()
        self.total.setText('Всего: —'); self.metrics.setText('Скорость: —')
        for i in range(8): self.table.item(i,2).setText('—')
        self.open_button.setEnabled(False); self.play_button.setEnabled(False)
        self.output = ROOT / 'reports' / ('gui_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6])
        args = ['-u','-m','src.video','--weights',str(weights),'--source',str(source),'--output',str(self.output), '--axis',axis,'--direction',str(direction),'--position',str(self.position.value()),'--margin',str(self.margin.value()),'--conf',str(self.conf.value()),'--device',self.device.currentData(),'--tracker',tracker]
        self.cancelled = False; self.set_running(True); self.status.setText('Обработка видео…')
        self.proc.start(sys.executable,args)

    def read_log(self):
        content = bytes(self.proc.readAllStandardOutput()).decode('utf-8',errors='replace')
        if content: self.log.appendPlainText(content.rstrip())

    def process_error(self,error):
        self.log.appendPlainText(self.proc.errorString())
        if error == QProcess.ProcessError.FailedToStart:
            self.set_running(False); self.status.setText('Не удалось запустить обработку'); self.preview.setText('Ошибка запуска')

    def stop(self):
        self.cancelled = True; self.status.setText('Отмена обработки…'); self.stop_button.setEnabled(False)
        self.proc.terminate(); QTimer.singleShot(2000, self.kill_if_cancelled)

    def kill_if_cancelled(self):
        if self.cancelled and self.proc.state() != QProcess.ProcessState.NotRunning: self.proc.kill()

    def finished(self, code, exit_status):
        self.read_log(); self.set_running(False)
        self.open_button.setEnabled(bool(self.output and self.output.is_dir()))
        if self.cancelled or code != 0 or exit_status != QProcess.ExitStatus.NormalExit:
            self.status.setText('Отменено. Частичные файлы не являются отчётом.' if self.cancelled else 'Ошибка обработки. См. журнал.')
            self.preview.setText('Обработка не завершена'); return
        try:
            data = json.loads((self.output/'summary.json').read_text(encoding='utf-8'))
            self.total.setText(f"Всего: {data['total']}")
            self.metrics.setText(f"{data['frames']} кадров · {data['processing_fps']:.2f} FPS\nВремя: {data['processing_seconds']:.2f} с · ID: {data['unique_track_ids']}")
            for i,name in enumerate(CLASSES): self.table.item(i,2).setText(str(data['counts'][name]))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            self.status.setText('Не удалось прочитать отчёт'); self.log.appendPlainText(str(exc)); return
        self.progress.setValue(1); self.status.setText('Готово: ' + str(self.output.relative_to(ROOT)))
        self.play_button.setEnabled(True); self.play()

    def open_output(self):
        if self.output: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output)))

    def stop_playback(self):
        self.timer.stop()
        if self.cap is not None: self.cap.release(); self.cap = None

    def play(self):
        if not self.output: return
        self.stop_playback(); self.cap = cv2.VideoCapture(str(self.output/'annotated.mp4'))
        if not self.cap.isOpened(): self.preview.setText('Видео не открывается. Откройте MP4 из папки отчёта.'); self.stop_playback(); return
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.timer.start(max(1, round(1000/fps)) if 0 < fps < 1000 else 200)
        self.next_frame()

    def next_frame(self):
        if self.cap is None: return
        ok, frame = self.cap.read()
        if not ok: self.stop_playback(); return
        rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); h,w = rgb.shape[:2]
        img = QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(img).scaled(self.preview.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
        self.preview.setPixmap(pix)

    def closeEvent(self,event):
        if self.proc.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(self,'Обработка','Сначала завершите обработку или нажмите «Отмена».'); event.ignore(); return
        self.stop_playback(); event.accept()


def main():
    # OpenCV wheels may set a Qt plugin path for their own Qt version.
    if 'cv2' in os.environ.get('QT_QPA_PLATFORM_PLUGIN_PATH',''):
        os.environ.pop('QT_QPA_PLATFORM_PLUGIN_PATH',None)
    if 'cv2' in os.environ.get('QT_QPA_FONTDIR',''):
        os.environ.pop('QT_QPA_FONTDIR',None)
    app = QApplication(sys.argv); window = Window(); window.show(); return app.exec()


if __name__ == '__main__':
    sys.exit(main())
