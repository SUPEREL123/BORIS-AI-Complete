"""Human identity assignment, BORIS event coding, and individual extraction in one player."""
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPixmap, QPolygonF
from PySide6.QtWidgets import QAbstractItemView, QComboBox, QDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from . import config as cfg
from .animal_actions import DEFAULT_VLM_MODEL, FatalVLMError, behavior_choices, describe_sample, merge_intervals
from .animal_review_project import ReviewSession
from .chat_segmentation import VideoReview, SegmentationProcess


class SuggestWorker(QThread):
    """VLM calls run here, in the GUI process, so the inference subprocess never holds the key."""
    progress = Signal(int, int)
    done = Signal(list)
    failed = Signal(str)

    def __init__(self, samples, behaviors, model, api_key, parent=None):
        super().__init__(parent)
        self.samples, self.behaviors, self.model, self.api_key = samples, behaviors, model, api_key
        self.cancelled = False

    def _one(self, sample):
        if self.cancelled:
            return None
        try:
            return describe_sample(sample, self.behaviors, self.model, self.api_key)
        except FatalVLMError:
            raise
        except Exception as exc:
            return {**sample, 'behavior': None, 'error': str(exc)}

    def run(self):
        results, fatal = [], ''
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(self._one, s) for s in self.samples]
            for future in as_completed(futures):
                try:
                    item = future.result()
                except FatalVLMError as exc:
                    self.cancelled, fatal = True, str(exc)
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
                if item is not None:
                    results.append(item)
                self.progress.emit(len(results), len(self.samples))
        if fatal:
            self.failed.emit(fatal)
        elif self.cancelled:
            self.failed.emit('AI suggestions cancelled; nothing was saved.')
        elif not any(r.get('behavior') for r in results):
            self.failed.emit('Every vision request failed: ' + (results[0].get('error', '') if results else 'no samples'))
        else:
            self.done.emit(results)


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


STATUS = {'pending':('#2e7d32','to review'),'accepted':('#1565c0','accepted'),'rejected':('#888888','rejected'),'unknown':('#e65100','no confident match')}


class SuggestionDetails(QDialog):
    """Everything a reviewer might want, kept off the main window."""
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.setWindowTitle('AI behavior suggestions — details')
        self.resize(940,460)
        layout = QVBoxLayout(self)
        self.stats = QLabel('')
        self.stats.setWordWrap(True)
        layout.addWidget(self.stats)
        self.table = QTableWidget(0,7)
        self.table.setHorizontalHeaderLabels(['Animal (track)','Subject','Suggested behavior','Start (s)','End (s)','Status','Model saw'])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.itemSelectionChanged.connect(self.update_actions)
        self.table.cellDoubleClicked.connect(self.seek)
        layout.addWidget(self.table,1)
        row = QHBoxLayout()
        self.accept_btn = QPushButton('Accept selected')
        self.accept_btn.clicked.connect(lambda:owner.accept_rows(self.selected()))
        self.track_btn = QPushButton('Accept all pending for track')
        self.track_btn.clicked.connect(owner.accept_track)
        self.reject_btn = QPushButton('Reject selected')
        self.reject_btn.clicked.connect(owner.reject_rows)
        folder = QPushButton('Open crops folder')
        folder.clicked.connect(self.open_crops)
        close = QPushButton('Close')
        close.clicked.connect(self.close)
        for item in [self.accept_btn,self.track_btn,self.reject_btn,folder,close]: row.addWidget(item)
        row.addStretch(1)
        layout.addLayout(row)
        note = QLabel('Accepted rows become BORIS events after the usual checks (subject, overlap, time range). Nothing is written until you accept.')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.refresh()

    def selected(self):
        return sorted({index.row() for index in self.table.selectedIndexes()})

    def refresh(self):
        run = self.owner.session.record.get('ai_action_suggestions') or {}
        items = run.get('items',[])
        mapping = self.owner.session.record['track_subjects']
        self.table.setRowCount(len(items))
        for i,item in enumerate(items):
            end = '' if item['end'] is None else f"{item['end']:.3f}"
            values = [item['track_id'],mapping.get(str(item['track_id']),'unassigned'),item['behavior'],f"{item['start']:.3f}",end,item['status'],item.get('description','')]
            for col,value in enumerate(values):
                self.table.setItem(i,col,QTableWidgetItem(str(value)))
        self.table.resizeColumnsToContents()
        if run:
            counts = {s:sum(i['status']==s for i in items) for s in ('pending','accepted','rejected','unknown')}
            failed = f" · {run['failed_samples']} crop(s) failed" if run.get('failed_samples') else ''
            self.stats.setText(f"{run['model']} · {run['samples']} crops every {run['sample_seconds']:.1f}s{failed} · "
                               f"{run['input_tokens'] + run['output_tokens']} tokens · ${run['cost']:.4f} · "
                               f"{counts['pending']} pending, {counts['accepted']} accepted, {counts['rejected']} rejected, {counts['unknown']} unmatched")
        self.update_actions()

    def update_actions(self):
        try:
            items = (self.owner.session.record.get('ai_action_suggestions') or {}).get('items',[])
        except Exception as exc:
            self.stats.setText(str(exc))
            for button in (self.accept_btn,self.track_btn,self.reject_btn): button.setEnabled(False)
            return
        statuses = [items[r]['status'] for r in self.selected() if r < len(items)]
        self.accept_btn.setEnabled('pending' in statuses)
        self.track_btn.setEnabled(len({items[r]['track_id'] for r in self.selected() if r < len(items)}) == 1)
        self.reject_btn.setEnabled(any(s in ('pending','unknown') for s in statuses))

    def seek(self,row,col):
        self.owner.seek_suggestion(row,col)

    def open_crops(self):
        run = self.owner.session.record.get('ai_action_suggestions') or {}
        path = run.get('crops_dir') or self.owner.result['output_dir']
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))


class AnimalLabelReview(VideoReview):
    def __init__(self, result, panel):
        self.session = ReviewSession(panel.parent_window,result)
        self.panel = panel
        self.result = result
        self.pending_state = None
        self.export_process = None
        self.action_process = None
        self.suggest_worker = None
        self.masks = FrameMasks(Path(result['output_dir'])/'masks.jsonl')
        super().__init__(result,panel)
        self.setWindowTitle('Label tracked animals in BORIS')
        self.resize(1140,900)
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
        self.details = None
        self._auto_details = False
        self._ai_items, self._ai_mapping, self._shown_suggestion = [], {}, None
        card = QFrame()
        card.setStyleSheet('QFrame{background:#f3f7f3; border:1px solid #cfe0cf; border-radius:6px;}')
        card_layout = QHBoxLayout(card)
        self.ai_thumb = QLabel()
        self.ai_thumb.setFixedSize(120,80)
        self.ai_thumb.setStyleSheet('background:#000; border-radius:4px;')
        card_layout.addWidget(self.ai_thumb)
        text = QVBoxLayout()
        self.ai_title = QLabel('')
        self.ai_title.setStyleSheet('color:#555; border:none;')
        self.ai_behavior = QLabel('')
        self.ai_time = QLabel('')
        self.ai_time.setStyleSheet('color:#666; border:none;')
        for item in [self.ai_title,self.ai_behavior,self.ai_time]: text.addWidget(item)
        card_layout.addLayout(text,1)
        self.ai_accept = QPushButton('Accept this')
        self.ai_accept.clicked.connect(self.accept_current)
        card_layout.addWidget(self.ai_accept)
        self.ai_card = card
        card.hide()
        layout.insertWidget(layout.indexOf(self.video)+1,card)
        row = QHBoxLayout()
        self.suggest_btn = QPushButton('Suggest behaviors (AI)')
        self.suggest_btn.setToolTip('Send ~1 crop per second per track to a vision model; you accept or reject each suggestion.')
        self.suggest_btn.clicked.connect(lambda:self.action(lambda:self.hint.setText(self.suggest_behaviors())))
        self.cancel_suggest_btn = QPushButton('Cancel AI')
        self.cancel_suggest_btn.clicked.connect(self.cancel_suggestions)
        self.cancel_suggest_btn.hide()
        self.suggest_info = QLabel('')
        self.suggest_info.setStyleSheet('color:#666;')
        self.details_btn = QPushButton('Details…')
        self.details_btn.setToolTip('Show every suggestion, the model\'s description, tokens, cost and crops folder.')
        self.details_btn.clicked.connect(lambda:self.action(self.open_details))
        self.details_btn.setVisible(False)
        ai_row = QWidget()
        ai_layout = QHBoxLayout(ai_row)
        ai_layout.setContentsMargins(0,0,0,0)
        for item in [self.suggest_btn,self.cancel_suggest_btn,self.suggest_info]: ai_layout.addWidget(item)
        ai_layout.addStretch(1)
        ai_layout.addWidget(self.details_btn)
        layout.insertWidget(layout.indexOf(card)+1,ai_row)
        self.player.positionChanged.connect(self._update_now)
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
        run = self.session.record.get('ai_action_suggestions') or {}
        self._ai_items = run.get('items',[])
        self._ai_mapping = dict(mapping)
        self._shown_suggestion = None
        self.ai_card.setVisible(bool(self._ai_items))
        self.details_btn.setVisible(bool(self._ai_items))
        if run:
            pending = sum(i['status']=='pending' for i in self._ai_items)
            accepted = sum(i['status']=='accepted' for i in self._ai_items)
            self.suggest_info.setText(f"{pending} to review · {accepted} accepted" if pending else f"All {len(self._ai_items)} suggestions reviewed")
        else:
            self.suggest_info.setText('')
        if self.details:
            self.details.refresh()
        self._update_now()
        self.update_buttons()

    def update_buttons(self,*_):
        if not hasattr(self,'ai_accept'): return
        try:
            self.session.check()
        except Exception as exc:
            self.hint.setText(str(exc))
            for widget in (self.point,self.start,self.stop,self.assign_btn,self.export_btn,self.undo_btn,self.suggest_btn,self.ai_accept):
                widget.setEnabled(False)
            return
        tid = self.track.currentData()
        assigned = self.session.record['track_subjects'].get(str(tid)) if tid else None
        behavior = next((b for b in self.session.window.pj[cfg.ETHOGRAM].values() if b['code']==self.behavior.currentData()),{})
        busy = bool(self.pending_state)
        suggesting = bool(self.action_process or self.suggest_worker)
        self.point.setEnabled(bool(assigned) and behavior.get('type')==cfg.POINT_EVENT and not busy)
        self.start.setEnabled(bool(assigned) and behavior.get('type')==cfg.STATE_EVENT and not busy)
        self.stop.setEnabled(busy)
        self.cancel_state_btn.setEnabled(busy)
        for item in [self.track,self.subject,self.assign_btn,self.add_subject_btn,self.behavior,self.add_behavior_btn,self.open_boris]:
            item.setEnabled(not busy)
        self.export_btn.setEnabled(bool(assigned) and not busy and self.export_process is None)
        self.undo_btn.setEnabled(bool(self.session.record['human_labels']) and not busy)
        self.suggest_btn.setEnabled(not busy and not suggesting)
        self.details_btn.setEnabled(bool(self._ai_items) and not busy)
        self._update_now()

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

    def selected_suggestions(self):
        return self.details.selected() if self.details else []

    def open_details(self):
        if self.details is None:
            self.details = SuggestionDetails(self)
        self.details.refresh()
        self.details.show()
        self.details.raise_()
        self.details.activateWindow()
        return self.details

    def _current_suggestion(self, tid, t):
        for index, item in enumerate(self._ai_items):
            if str(item['track_id']) != str(tid):
                continue
            if item['end'] is not None and item['start']-.05 <= t <= item['end']:
                return index, item
            if item['end'] is None and abs(t-item['start']) <= .5:
                return index, item
        return None

    def _update_now(self,*_):
        if not hasattr(self,'ai_card'): return
        if not self._ai_items:
            self.ai_card.hide()
            return
        self.ai_card.show()
        tid = self.track.currentData()
        subject = self._ai_mapping.get(str(tid),'unassigned') if tid is not None else ''
        self.ai_title.setText(f"Track {tid} → {subject}" if tid is not None else 'No track selected')
        current = self._current_suggestion(tid,self.source_time()) if tid is not None else None
        if current is None:
            self.ai_behavior.setText('No AI suggestion at this time')
            self.ai_behavior.setStyleSheet('color:#777; font-size:13pt; border:none;')
            self.ai_time.setText('')
            self.ai_thumb.clear()
            self.ai_accept.hide()
            self._shown_suggestion = None
            return
        index, item = current
        color, label = STATUS[item['status']]
        self.ai_behavior.setText('Suggested: ' + (item['behavior'] if item['status'] != 'unknown' else 'no confident match'))
        self.ai_behavior.setStyleSheet(f'color:{color}; font-size:16pt; font-weight:600; border:none;')
        span = f"{item['start']:.1f}–{item['end']:.1f} s" if item['end'] is not None else f"at {item['start']:.1f} s"
        self.ai_time.setText(f"{span} · {item['samples']} crop{'s' if item['samples'] != 1 else ''} · {label}")
        self.ai_accept.setVisible(item['status'] == 'pending')
        if index != self._shown_suggestion:
            pixmap = QPixmap(item.get('thumb') or item.get('image') or '')
            self.ai_thumb.setPixmap(pixmap.scaled(self.ai_thumb.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation) if not pixmap.isNull() else QPixmap())
            self._shown_suggestion = index

    def accept_current(self):
        current = self._current_suggestion(self.track.currentData(),self.source_time())
        if current:
            self.accept_rows([current[0]])

    def suggest_behaviors(self, confirm=True, auto_details=False):
        """Start crops → VLM → merged intervals. Returns a status line; raises when nothing starts."""
        self._auto_details = auto_details
        if self.action_process or self.suggest_worker:
            raise ValueError('AI behavior suggestions are already running for this result.')
        if self.pending_state:
            raise ValueError('Finish or cancel the current state interval first.')
        behaviors = behavior_choices(self.session.window.pj[cfg.ETHOGRAM])
        if not behaviors:
            raise ValueError('Add Point or State behaviors first; AI suggestions are limited to the project ethogram.')
        key = self.panel.api_key_input.text().strip()
        if not key:
            raise ValueError('Enter an OpenRouter API key in the AI panel first.')
        model = os.environ.get('BORIS_VLM_MODEL', DEFAULT_VLM_MODEL)
        job = self.session.action_job()
        if confirm:
            answer = QMessageBox.question(self,'Send animal crops to OpenRouter?',
                f"About one cropped frame per second for {len(job['track_ids'])} track(s), at most {job['max_crops']} images, "
                f"will be sent to {model} through OpenRouter. Provider charges apply.\n\n"
                'Suggestions become BORIS events only after you accept them. Continue?')
            if answer != QMessageBox.StandardButton.Yes:
                raise ValueError('Cancelled; no frames were sent.')
        self.player.pause()
        self.action_process = SegmentationProcess(job,lambda pct,msg:self.hint.setText(f'{pct}% — {msg}'),
            lambda manifest:self._crops_done(manifest,behaviors,model,key),self._suggest_failed,self)
        self.cancel_suggest_btn.show()
        self.update_buttons()
        try:
            self.action_process.launch()
        except Exception:
            self._suggest_failed('Could not start the local crop step.')
            raise
        return f"Preparing local crops for track(s) {', '.join(map(str,job['track_ids']))}; {model} will then suggest behaviors for you to accept or reject."

    def _crops_done(self,manifest,behaviors,model,key):
        self.action_process = None
        worker = SuggestWorker(manifest['samples'],behaviors,model,key,self)
        worker.progress.connect(lambda n,total:self.hint.setText(f'AI described {n}/{total} crops…'))
        worker.done.connect(lambda samples:self._suggestions_done(samples,manifest,behaviors,model))
        worker.failed.connect(self._suggest_failed)
        worker.finished.connect(worker.deleteLater)
        self.suggest_worker = worker
        self.hint.setText(f"Sending {len(manifest['samples'])} crops to {model}…")
        worker.start()

    def _release_worker(self):
        # Signals are emitted as run() returns, so this wait is brief; it keeps the thread from outliving the window.
        worker, self.suggest_worker = self.suggest_worker, None
        if worker:
            worker.wait()
        self.cancel_suggest_btn.hide()

    def _suggestions_done(self,samples,manifest,behaviors,model):
        self._release_worker()
        try:
            lo = self.result.get('start_seconds',0)
            hi = min(lo+self.result['duration_seconds'],self.result['source_duration_seconds'])
            items = merge_intervals(samples,{b['code']:b['type'] for b in behaviors},manifest['sample_seconds'],lo,hi)
            Path(manifest['output_dir'],'descriptions.json').write_text(json.dumps(samples,indent=2))
            run = {'run_id':Path(manifest['output_dir']).name,'model':model,'created':datetime.now().isoformat(timespec='seconds'),
                   'sample_seconds':manifest['sample_seconds'],'track_ids':manifest['track_ids'],'samples':len(samples),
                   'failed_samples':sum(not s.get('behavior') for s in samples),'crops_dir':manifest['output_dir'],
                   'input_tokens':sum(s.get('input_tokens',0) for s in samples),'output_tokens':sum(s.get('output_tokens',0) for s in samples),
                   'cost':round(sum(s.get('cost',0) for s in samples),6),'items':items}
            self.session.store_suggestions(run)
            self.refresh()
            pending = sum(i['status']=='pending' for i in items)
            self.hint.setText(f"{pending} AI suggestions ready. Nothing is logged until you accept; press Details… to review them.")
            if self._auto_details and items:
                self.open_details()
        except Exception as exc:
            self.hint.setText(f'Could not save AI suggestions: {exc}')
            self.update_buttons()

    def _suggest_failed(self,error):
        self.action_process = None
        self._release_worker()
        self.hint.setText(error)
        self.update_buttons()

    def cancel_suggestions(self):
        if self.action_process:
            self.action_process.cancel()
        if self.suggest_worker:
            self.suggest_worker.cancelled = True
        self.hint.setText('Cancelling AI suggestions…')

    def accept_rows(self,rows):
        saved, errors = 0, []
        items = (self.session.record.get('ai_action_suggestions') or {}).get('items',[])
        for row in rows:
            if items[row]['status'] != 'pending':
                continue
            try:
                self.session.accept_suggestion(row)
                saved += 1
            except Exception as exc:
                errors.append(f"track {items[row]['track_id']} {items[row]['behavior']} @ {items[row]['start']:.2f}s: {exc}")
        self.refresh()
        self.hint.setText(f'{saved} suggestion(s) saved as BORIS events.' + (' Not saved — ' + '; '.join(errors[:3]) if errors else ''))

    def accept_track(self):
        selected = self.selected_suggestions()
        if not selected: return
        items = (self.session.record.get('ai_action_suggestions') or {}).get('items',[])
        tid = items[selected[0]]['track_id']
        self.accept_rows([i for i,item in enumerate(items) if item['track_id']==tid and item['status']=='pending'])

    def reject_rows(self):
        def run():
            for row in self.selected_suggestions():
                if self.session.record['ai_action_suggestions']['items'][row]['status'] in ('pending','unknown'):
                    self.session.reject_suggestion(row)
            self.refresh()
            self.hint.setText('Rejected; no events were written.')
        self.action(run)

    def seek_suggestion(self,row,col):
        if not 0 <= row < len(self._ai_items): return
        target = (self._ai_items[row]['start']-self.result.get('start_seconds',0))*1000
        self.player.pause()
        self.player.setPosition(max(0,min(int(target),self.player.duration())))

    def closeEvent(self,event):
        if self.export_process:
            self.hint.setText('Wait for export or cancel it before closing this window.')
            event.ignore(); return
        if self.action_process or self.suggest_worker:
            self.hint.setText('Wait for AI suggestions or click Cancel AI before closing this window.')
            event.ignore(); return
        if self.pending_state:
            answer = QMessageBox.question(self,'Unfinished state','Discard the pending start? No label has been saved.',QMessageBox.StandardButton.Discard|QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Discard:
                event.ignore(); return
        super().closeEvent(event)
