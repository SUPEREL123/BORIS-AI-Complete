"""Human identity assignment, BORIS event coding, and individual extraction in one player."""
import json
from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPolygonF
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QInputDialog, QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem

from . import config as cfg
from .animal_review_project import ReviewSession
from .chat_segmentation import VideoReview, SegmentationProcess


class FrameMasks:
    """Keep line offsets, not all polygons, in the GUI's memory."""
    def __init__(self, path):
        self.path = Path(path)
        self.offsets = []
        with self.path.open('rb') as f:
            while True:
                offset = f.tell()
                if not f.readline(): break
                self.offsets.append(offset)

    def frame(self, index):
        if not self.offsets:
            return {'instances':[]}
        index = max(0,min(len(self.offsets)-1,index))
        with self.path.open('rb') as f:
            f.seek(self.offsets[index])
            return json.loads(f.readline())

    def pick(self, index, x, y):
        hits = []
        for instance in self.frame(index)['instances']:
            polygon = QPolygonF([QPointF(*point) for point in instance.get('polygon',[])])
            if instance.get('track_id') is not None and polygon.containsPoint(QPointF(x,y),Qt.FillRule.OddEvenFill):
                rect = polygon.boundingRect()
                hits.append((rect.width()*rect.height(),instance['track_id']))
        return min(hits)[1] if hits else None


class AnimalLabelReview(VideoReview):
    def __init__(self, result, panel):
        self.session = ReviewSession(panel.parent_window,result)
        self.result = result
        self.pending_state = None
        self.export_process = None
        self.masks = FrameMasks(Path(result['output_dir'])/'masks.jsonl')
        super().__init__(result,panel)
        self.setWindowTitle('Label tracked animals in BORIS')
        self.resize(1140,800)
        self.video.setMinimumHeight(160)
        self.video.installEventFilter(self)
        layout = self.layout()
        self.project_info = QLabel(f"Project: {Path(self.session.project_path).name} | Observation: {self.session.oid} | Labels save automatically")
        layout.insertWidget(0,self.project_info)
        self.hint = QLabel('Click an animal in the video, or choose its ID below. Assign a subject before labeling.')
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        row = QHBoxLayout()
        self.track = QComboBox()
        self.track.setMinimumContentsLength(14)
        self.track.currentIndexChanged.connect(self.update_buttons)
        self.subject = QComboBox()
        self.assign_btn = QPushButton('Assign track → subject')
        self.assign_btn.clicked.connect(self.assign)
        self.add_subject_btn = QPushButton('Add subject…')
        self.add_subject_btn.clicked.connect(self.add_subject)
        for item in [QLabel('Track'),self.track,QLabel('Subject'),self.subject,self.assign_btn,self.add_subject_btn]: row.addWidget(item)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.behavior = QComboBox()
        self.behavior.currentIndexChanged.connect(self.update_buttons)
        self.add_behavior_btn = QPushButton('Add behavior…')
        self.add_behavior_btn.clicked.connect(self.add_behavior)
        self.point = QPushButton('Log point now')
        self.point.clicked.connect(self.log_point)
        self.start = QPushButton('Start state')
        self.start.clicked.connect(self.start_state)
        self.stop = QPushButton('Stop state + save')
        self.stop.clicked.connect(self.stop_state)
        self.cancel_state_btn = QPushButton('Cancel start')
        self.cancel_state_btn.clicked.connect(self.cancel_state)
        for item in [QLabel('Behavior'),self.behavior,self.add_behavior_btn,self.point,self.start,self.stop,self.cancel_state_btn]: row.addWidget(item)
        layout.addLayout(row)
        self.events = QTableWidget(0,4)
        self.events.setHorizontalHeaderLabels(['Source seconds','Subject','Behavior','Event / boundary'])
        self.events.setMaximumHeight(120)
        self.events.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.events.cellDoubleClicked.connect(self.seek_event)
        layout.addWidget(self.events)
        row = QHBoxLayout()
        self.undo_btn = QPushButton('Undo last review label')
        self.undo_btn.clicked.connect(self.undo_label)
        self.open_boris = QPushButton('Open original observation in BORIS')
        self.open_boris.clicked.connect(self.open_in_boris)
        self.export_mode = QComboBox()
        self.export_mode.addItems(['Individual crop','Masked individual (black background)'])
        self.export_btn = QPushButton('Export assigned individual')
        self.export_btn.clicked.connect(self.export_individual)
        self.cancel_export_btn = QPushButton('Cancel export')
        self.cancel_export_btn.clicked.connect(lambda:self.export_process.cancel() if self.export_process else None)
        self.cancel_export_btn.hide()
        for item in [self.undo_btn,self.open_boris,self.export_mode,self.export_btn,self.cancel_export_btn]: row.addWidget(item)
        layout.addLayout(row)
        self.refresh()

    def refresh(self):
        self.session.check()
        old = self.track.currentData()
        self.track.blockSignals(True)
        self.track.clear()
        mapping = self.session.record['track_subjects']
        for tid in sorted(self.result.get('track_frame_counts',{}),key=int):
            self.track.addItem(f"id:{tid} → {mapping.get(str(tid),'unassigned')}",str(tid))
        self.track.setCurrentIndex(max(0,self.track.findData(old)))
        self.track.blockSignals(False)
        current_subject = self.subject.currentText()
        self.subject.clear()
        self.subject.addItems([s['name'] for s in self.session.window.pj[cfg.SUBJECTS].values()])
        if current_subject: self.subject.setCurrentText(current_subject)
        current_behavior = self.behavior.currentData()
        self.behavior.blockSignals(True)
        self.behavior.clear()
        for b in self.session.window.pj[cfg.ETHOGRAM].values():
            self.behavior.addItem(f"{b['code']} ({b['type']})",b['code'])
        if current_behavior: self.behavior.setCurrentIndex(self.behavior.findData(current_behavior))
        self.behavior.blockSignals(False)
        events = self.session.window.pj[cfg.OBSERVATIONS][self.session.oid][cfg.EVENTS]
        self.events.setRowCount(len(events))
        states = {}
        ethogram = {b['code']:b['type'] for b in self.session.window.pj[cfg.ETHOGRAM].values()}
        for i,event in enumerate(events):
            kind = 'Point'
            key = (event[1],event[2],event[3])
            if ethogram.get(event[2]) in cfg.STATE_EVENT_TYPES:
                states[key] = not states.get(key,False)
                kind = 'Start' if states[key] else 'Stop'
            for col,value in enumerate([f'{float(event[0]):.3f}',event[1],event[2],kind]):
                self.events.setItem(i,col,QTableWidgetItem(str(value)))
        self.events.resizeColumnsToContents()
        self.update_buttons()

    def update_buttons(self,*_):
        if not hasattr(self,'export_btn'): return
        try:
            self.session.check()
        except Exception as exc:
            self.hint.setText(str(exc))
            for widget in (self.point,self.start,self.stop,self.assign_btn,self.export_btn,self.undo_btn):
                widget.setEnabled(False)
            return
        tid = self.track.currentData()
        assigned = self.session.record['track_subjects'].get(str(tid)) if tid else None
        behavior = next((b for b in self.session.window.pj[cfg.ETHOGRAM].values() if b['code']==self.behavior.currentData()),{})
        busy = bool(self.pending_state)
        self.point.setEnabled(bool(assigned) and behavior.get('type')==cfg.POINT_EVENT and not busy)
        self.start.setEnabled(bool(assigned) and behavior.get('type')==cfg.STATE_EVENT and not busy)
        self.stop.setEnabled(busy)
        self.cancel_state_btn.setEnabled(busy)
        for item in [self.track,self.subject,self.assign_btn,self.add_subject_btn,self.behavior,self.add_behavior_btn,self.open_boris]:
            item.setEnabled(not busy)
        self.export_btn.setEnabled(bool(assigned) and not busy and self.export_process is None)
        self.undo_btn.setEnabled(bool(self.session.record['human_labels']) and not busy)

    def eventFilter(self,obj,event):
        if obj is self.video and event.type()==QEvent.Type.MouseButtonPress and event.button()==Qt.MouseButton.LeftButton:
            if self.pending_state:
                self.hint.setText('Finish or cancel the current state interval before selecting another animal.')
                return True
            w,h = self.result['output_width'],self.result['output_height']
            scale = min(self.video.width()/w,self.video.height()/h)
            left,top = (self.video.width()-w*scale)/2,(self.video.height()-h*scale)/2
            x,y = (event.position().x()-left)/scale,(event.position().y()-top)/scale
            tid = self.masks.pick(int(self.player.position()/1000*self.result['fps']),x,y)
            if tid is not None:
                self.player.pause()
                self.track.setCurrentIndex(self.track.findData(str(tid)))
                self.hint.setText(f'Selected track {tid}. Choose its subject and click Assign track → subject.')
            else: self.hint.setText('No tracked mask at that point. Choose an ID from the Track list.')
            return True
        return super().eventFilter(obj,event)

    def action(self,fn):
        try: fn()
        except Exception as exc: self.hint.setText(str(exc))

    def assign(self):
        def run():
            self.session.assign(self.track.currentData(),self.subject.currentText())
            self.refresh()
            self.hint.setText('Assignment saved in the BORIS project. You can assign other fragments to the same subject after reviewing them.')
        self.action(run)

    def add_subject(self):
        name,ok = QInputDialog.getText(self,'Add BORIS subject','Subject name')
        if ok and name.strip(): self.action(lambda:(self.session.add_subject(name),self.refresh(),self.subject.setCurrentText(name.strip())))

    def add_behavior(self):
        code,ok = QInputDialog.getText(self,'Add behavior','Behavior code')
        if not ok or not code.strip(): return
        kind,ok = QInputDialog.getItem(self,'Behavior type','Type',[cfg.STATE_EVENT,cfg.POINT_EVENT],0,False)
        if ok: self.action(lambda:(self.session.add_behavior(code,kind),self.refresh()))

    def source_time(self):
        return round(self.result.get('start_seconds',0)+self.player.position()/1000,3)

    def log_point(self):
        def run():
            self.session.save_label(self.track.currentData(),self.behavior.currentData(),self.source_time())
            self.hint.setText('Point event saved in BORIS at the original video timestamp.')
            self.refresh()
        self.action(run)

    def start_state(self):
        self.pending_state = (self.track.currentData(),self.behavior.currentData(),self.source_time())
        self.hint.setText(f'State started at source {self.pending_state[2]:.3f}s. Move to the end and click Stop state + save.')
        self.update_buttons()

    def stop_state(self):
        def run():
            tid,code,start = self.pending_state
            self.session.save_label(tid,code,start,self.source_time())
            self.pending_state = None
            self.hint.setText('Paired state interval saved in BORIS at original-video timestamps.')
            self.refresh()
        self.action(run)

    def cancel_state(self):
        self.pending_state = None
        self.hint.setText('Pending start cancelled; no state boundaries were written.')
        self.update_buttons()

    def seek_event(self,row,col):
        target = (float(self.events.item(row,0).text())-self.result.get('start_seconds',0))*1000
        self.player.pause()
        self.player.setPosition(max(0,min(int(target),self.player.duration())))

    def undo_label(self):
        def run():
            self.session.undo_last()
            self.refresh()
            self.hint.setText('Last label from this review removed and project saved.')
        self.action(run)

    def open_in_boris(self):
        def run():
            from . import observation_operations
            self.session.check()
            self.player.pause()
            error = observation_operations.load_observation(self.session.window,self.session.oid,mode=cfg.OBS_START)
            if error: raise ValueError(error)
            self.close()
        self.action(run)

    def export_individual(self):
        def run():
            tid = self.track.currentData()
            subject = self.session.record['track_subjects'].get(str(tid))
            job = self.session.export_job(subject,self.export_mode.currentIndex()==1)
            self.export_process = SegmentationProcess(job,lambda pct,msg:self.hint.setText(f'{pct}% — {msg}'),self.export_done,self.export_failed,self)
            self.cancel_export_btn.show()
            try:
                self.export_process.launch()
            except Exception as exc:
                self.export_failed(str(exc))
            self.update_buttons()
        self.action(run)

    def export_done(self,result):
        self.export_process = None
        self.cancel_export_btn.hide()
        self.hint.setText(f"Individual video saved: {result['output_video']}")
        self.update_buttons()
        QDesktopServices.openUrl(QUrl.fromLocalFile(result['output_video']))

    def export_failed(self,error):
        self.export_process = None
        self.cancel_export_btn.hide()
        self.hint.setText(error)
        self.update_buttons()

    def closeEvent(self,event):
        if self.export_process:
            self.hint.setText('Wait for export or cancel it before closing this window.')
            event.ignore(); return
        if self.pending_state:
            answer = QMessageBox.question(self,'Unfinished state','Discard the pending start? No label has been saved.',QMessageBox.StandardButton.Discard|QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Discard:
                event.ignore(); return
        super().closeEvent(event)
