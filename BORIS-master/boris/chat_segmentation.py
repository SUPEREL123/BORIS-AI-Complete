"""Chat segmentation jobs and a local video review window. Heavy ML runs in a subprocess."""
import json
import os
import sys
import uuid
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, QTimer, QUrl, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout

ROOT = Path(__file__).resolve().parents[2]


def available_videos(window, attached=()):
    from . import config as cfg
    from . import project_functions
    paths = {str(Path(p).expanduser().resolve()) for p in attached if Path(p).is_file()}
    for obs in window.pj.get(cfg.OBSERVATIONS, {}).values():
        for files in obs.get(cfg.FILE, {}).values():
            for path in files:
                full = project_functions.full_path(path, getattr(window, 'projectFileName', ''))
                if full and Path(full).is_file():
                    paths.add(str(Path(full).resolve()))
    return sorted(paths)


def prepare_job(args, allowed_paths):
    from .chat_segmentation_runner import validate_job
    if not isinstance(args, dict) or set(args) - {'video_path', 'animals', 'confidence', 'start_seconds', 'max_seconds', 'track'}:
        raise ValueError('Invalid segmentation arguments')
    path = args.get('video_path')
    if not path and len(allowed_paths) == 1:
        path = allowed_paths[0]
    if not isinstance(path, str) or not path:
        raise ValueError('Attach a video or specify one from the current observation first.')
    resolved = str(Path(path).expanduser().resolve())
    if resolved not in allowed_paths:
        raise ValueError('Select this video with the attachment button first, or add it to a BORIS observation.')
    job = {'video_path': resolved, 'prompts': args.get('animals'), 'confidence': args.get('confidence', .25),
           'start_seconds': args.get('start_seconds', 0), 'max_seconds': args.get('max_seconds', 0),
           'track': args.get('track', True), 'output_fps': 15,
           'output_dir': str(ROOT / 'ai_results' / uuid.uuid4().hex)}
    validate_job(job)
    return job


def inference_runtime():
    configured = os.environ.get('BORIS_YOLO_PYTHON')
    if configured:
        python = Path(configured).expanduser()
        if not python.is_file():
            raise ValueError('BORIS_YOLO_PYTHON does not point to an existing Python executable.')
    else:
        python = next((p for p in (ROOT / '.venv-yoloe/bin/python', ROOT.parent / '.venv-yoloe/bin/python') if p.is_file()), Path(sys.executable))
    cache = Path(os.environ.get('BORIS_YOLO_CACHE', str(ROOT / '.yoloe-cache'))).expanduser()
    # Reuse the model/encoder downloaded during the local prototype when present.
    if not os.environ.get('BORIS_YOLO_CACHE') and (ROOT.parent / 'mobileclip2_b.ts').is_file():
        cache = ROOT.parent
    cache.mkdir(parents=True, exist_ok=True)
    return str(python), str(cache)


class SegmentationProcess(QProcess):
    """A QProcess owned by the panel; signals are connected before start."""
    def __init__(self, job, on_progress, on_done, on_failed, parent):
        super().__init__(parent)
        self.job = job
        self.runner_script = str(Path(__file__).with_name("chat_segmentation_runner.py"))
        self.on_progress, self.on_done, self.on_failed = on_progress, on_done, on_failed
        self.buffer = ''
        self.result = None
        self.failure = ''
        self.cancelled = False
        self.terminal = False
        self.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        for key in env.keys():
            if key.endswith('_API_KEY') or key in {'PYTHONPATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_PLUGIN_PATH'}:
                env.remove(key)
        self.setProcessEnvironment(env)
        self.readyReadStandardOutput.connect(self._read)
        self.started.connect(self._send)
        self.finished.connect(self._finished)
        self.errorOccurred.connect(self._error)
        self.timeout = QTimer(self)
        self.timeout.setSingleShot(True)
        self.timeout.timeout.connect(self._timed_out)
        self.kill_timer = QTimer(self)
        self.kill_timer.setSingleShot(True)
        self.kill_timer.timeout.connect(self.kill)

    def launch(self):
        python, cache = inference_runtime()
        self.setWorkingDirectory(cache)
        self.timeout.start(30 * 60 * 1000)
        self.start(python, ['-u', self.runner_script])

    def _send(self):
        self.write((json.dumps(self.job) + '\n').encode())
        self.closeWriteChannel()

    def cancel(self):
        if self.state() == QProcess.ProcessState.NotRunning:
            return
        self.cancelled = True
        self.terminate()
        self.kill_timer.start(5000)

    def _timed_out(self):
        self.failure = 'Segmentation exceeded the 30-minute job limit. Try a shorter interval.'
        self.cancel()

    def _read(self):
        self.buffer += bytes(self.readAllStandardOutput()).decode(errors='replace')
        lines = self.buffer.split('\n')
        self.buffer = lines.pop()
        for line in lines:
            if not line.startswith('BORIS_JOB '):
                continue
            try:
                data = json.loads(line[len('BORIS_JOB '):])
                if data['kind'] == 'progress':
                    self.on_progress(data['percent'], data['message'])
                elif data['kind'] == 'result':
                    self.result = data['result']
                elif data['kind'] == 'error':
                    self.failure = data['message']
            except (ValueError, KeyError, TypeError):
                self.failure = 'Invalid response from the segmentation process.'
        # Keep library output bounded without logging it (or credentials).
        self.buffer = self.buffer[-16000:]

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._finish_error('Could not start YOLOE. Check the Python environment in AI_CHAT.md.')

    def _finish_error(self, message):
        if self.terminal:
            return
        self.terminal = True
        self.timeout.stop()
        self.kill_timer.stop()
        self.on_failed(message)
        self.deleteLater()

    def _finished(self, code, status):
        self._read()
        if self.terminal:
            return
        self.timeout.stop()
        self.kill_timer.stop()
        if self.cancelled or code != 0 or not self.result:
            self._finish_error(self.failure or ('Segmentation cancelled.' if self.cancelled else 'YOLOE failed. Install the isolated inference dependencies listed in AI_CHAT.md.'))
        elif not Path(self.result.get('output_video') or self.result.get('manifest') or '').is_file():
            self._finish_error('The job finished without a playable output file.')
        else:
            self.terminal = True
            self.on_done(self.result)
            self.deleteLater()


class VideoReview(QDialog):
    def __init__(self, result, parent=None):
        super().__init__(parent)
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
        from PySide6.QtMultimediaWidgets import QVideoWidget
        self.setWindowTitle('YOLOE animal segmentation — review masks and IDs')
        self.resize(1080, 760)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        info = QLabel('Animals: ' + ', '.join(result['prompts']) + f" | {result['duration_seconds']:.1f}s | Tracking: {'on' if result['tracking'] else 'off'}\nIDs may change after overlap or occlusion. Track count is not the number of animals.")
        info.setWordWrap(True)
        layout.addWidget(info)
        video = QVideoWidget()
        self.video = video
        layout.addWidget(video, 1)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(video)
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.setRange(0, 0)
        self._updating_seek = False
        self.seek.valueChanged.connect(self._seek_changed)
        self.player.durationChanged.connect(lambda duration: self.seek.setRange(0, duration))
        self.player.positionChanged.connect(self._position)
        layout.addWidget(self.seek)
        row = QHBoxLayout()
        self.play = QPushButton('Play / Pause')
        self.play.clicked.connect(lambda: self.player.pause() if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState else self.player.play())
        self.clock = QLabel('0.0 / 0.0 s')
        row.addWidget(self.play)
        row.addWidget(self.clock)
        for text, path in [('Open MP4', result['output_video']), ('Open original', result['video_path']), ('Results folder', result['output_dir'])]:
            button = QPushButton(text)
            button.clicked.connect(lambda checked=False, p=path: QDesktopServices.openUrl(QUrl.fromLocalFile(p)))
            row.addWidget(button)
        layout.addLayout(row)
        self.error = QLabel('')
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        self.player.errorOccurred.connect(lambda *_: self.error.setText('Embedded playback failed. Use Open MP4 to view in your usual video player.'))
        self.player.setSource(QUrl.fromLocalFile(result['output_video']))
        self.player.play()
        self._media_retried = False

        def _ensure_media_loaded():
            if self.player.duration() == 0 and self.player.mediaStatus() != QMediaPlayer.MediaStatus.LoadedMedia:
                if not self._media_retried:
                    self._media_retried = True
                    self.player.setSource(QUrl.fromLocalFile(result['output_video']))
                    self.player.play()
                else:
                    self.error.setText('Embedded player could not load the result video. '
                                       'Use "Open MP4" to watch it, or restart BORIS and try again.')

        QTimer.singleShot(3500, self, _ensure_media_loaded)

    def _seek_changed(self, value):
        if not self._updating_seek:
            self.player.setPosition(value)

    def _position(self, position):
        if not self.seek.isSliderDown():
            self._updating_seek = True
            self.seek.setValue(position)
            self._updating_seek = False
        self.clock.setText(f'{position/1000:.1f} / {self.player.duration()/1000:.1f} s')

    def closeEvent(self, event):
        self.player.stop()
        super().closeEvent(event)
