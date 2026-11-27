import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PySide6.QtWidgets import QMainWindow
from boris import ai_assistant as ai
from boris import chat_segmentation as seg
from boris import config as cfg


def spin(qapp, condition, timeout=8):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.01)
    assert condition()


def test_job_requires_selected_video_and_valid_parameters(tmp_path):
    path = tmp_path/'animals.mp4'; path.touch()
    allowed = [str(path.resolve())]
    job = seg.prepare_job({'animals':['elephant']}, allowed)
    assert job['track'] is True
    assert job['video_path'] == str(path)
    assert job['output_dir'] != seg.prepare_job({'animals':['elephant']}, allowed)['output_dir']
    for args in [{'animals':[]}, {'animals':['elephant'], 'confidence':float('nan')},
                 {'animals':['elephant'], 'track':'yes'}, {'animals':['elephant'], 'start_seconds':-1},
                 {'animals':['elephant'], 'command':'rm'}]:
        with pytest.raises(ValueError):
            seg.prepare_job(args, allowed)
    with pytest.raises(ValueError, match='attachment'):
        seg.prepare_job({'animals':['cat'], 'video_path':str(path)}, [])


def test_process_success_failure_and_cancel(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(seg, 'inference_runtime', lambda: (sys.executable, str(tmp_path)))
    result_file = tmp_path/'output.mp4'; result_file.touch()
    fake = tmp_path/'fake_runner.py'
    fake.write_text('''import sys,json,time
job=json.loads(sys.stdin.readline())
print('BORIS_JOB '+json.dumps({'kind':'progress','percent':50,'message':'Working'}),flush=True)
if job.get('wait'): time.sleep(30)
if job.get('fail'):
 print('BORIS_JOB '+json.dumps({'kind':'error','message':'Bad source video'}),flush=True)
 sys.exit(1)
print('BORIS_JOB '+json.dumps({'kind':'result','result':{'output_video':job['output_video']}}),flush=True)
''')
    window = QMainWindow()
    try:
        for mode in ('success', 'fail', 'wait'):
            results, errors, progress = [], [], []
            job = {'output_video':str(result_file), mode:True}
            process = seg.SegmentationProcess(job, lambda *p:progress.append(p), results.append, errors.append, window)
            process.runner_script = str(fake)
            process.launch()
            if mode == 'wait':
                spin(qapp, lambda: bool(progress))
                process.cancel()
            spin(qapp, lambda: bool(results or errors))
            if mode == 'success':
                assert results == [{'output_video':str(result_file)}]
            else:
                assert not results and errors
                assert 'cancelled' in errors[0] if mode == 'wait' else 'Bad source' in errors[0]
    finally:
        window.close()


def test_chat_waits_for_segmentation_before_followup(qapp, tmp_path, monkeypatch):
    source = tmp_path/'elephants.mp4'; source.touch()
    window = QMainWindow(); window.pj = copy.deepcopy(cfg.EMPTY_PROJECT); window.observationId = ''
    window.project=True; window.projectFileName=str(tmp_path/'study.boris')
    Path(window.projectFileName).write_text(json.dumps(window.pj))
    panel = ai.AIChatPanel(window)
    monkeypatch.setattr(panel, 'ensure_project', lambda:True)
    panel.attached_videos = [str(source)]
    panel._project_ref = window.pj; panel._project_snapshot = copy.deepcopy(window.pj)
    panel._set_busy(True)
    callbacks = {}; requests = []; reviewed = []
    class FakeProcess:
        def __init__(self, job, progress, done, failed, parent):
            callbacks.update(done=done, failed=failed, job=job)
        def launch(self): pass
    monkeypatch.setattr(seg, 'SegmentationProcess', FakeProcess)
    monkeypatch.setattr(panel, '_request_next', lambda:requests.append(True))
    viewer = object()
    started = []
    monkeypatch.setattr(panel, '_review_result', lambda index: reviewed.append(index) or viewer)
    monkeypatch.setattr(panel, '_start_motion_detection', started.append)
    panel._on_reply({'role':'assistant','tool_calls':[{'id':'segment','function':{'name':'segment_animals','arguments':json.dumps({'animals':['elephant']})}},
                    {'id':'summary','function':{'name':'view_ethogram','arguments':'{}'}}]})
    assert not requests and panel.segmentation_process
    assert panel.seg_progress.isHidden() is False
    result = {'output_dir':str(tmp_path/'run1'), 'output_video':str(tmp_path/'result.mp4'), 'preview':str(tmp_path/'preview.jpg'),
              'prompts':['elephant'], 'video_path':str(source), 'frames':60, 'duration_seconds':4,'source_duration_seconds':4,'source_fps':15,'fps':15,
              'detections_by_prompt':{'elephant':120}, 'track_count':3, 'warning':'Track IDs require review', 'tracking':True}
    callbacks['done'](result)
    assert requests == [True]
    assert [m['tool_call_id'] for m in panel.messages if m['role']=='tool'] == ['segment','summary']
    assert panel.segmentation_results[0]['result_id']=='run1'
    assert reviewed == [0]
    assert started == [viewer]
    assert not panel.segmentation_process and panel.review_btn.isEnabled()
    assert len(window.pj[cfg.OBSERVATIONS])==1  # Linked source, but no inferred behavior events.
    assert not next(iter(window.pj[cfg.OBSERVATIONS].values()))[cfg.EVENTS]
    window.close()


@pytest.fixture
def playable_result(qapp, tmp_path):
    if not shutil.which('ffmpeg'):
        pytest.skip('FFmpeg is required for playback tests')
    from boris.animal_review_project import write_project
    window = QMainWindow()
    window.pj = copy.deepcopy(cfg.EMPTY_PROJECT)
    window.project = True
    window.observationId = ''
    window.projectFileName = str(tmp_path / 'study.boris')
    write_project(window.projectFileName, window.pj)
    source = tmp_path / 'animals.mov'
    output = tmp_path / 'run'
    output.mkdir()
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                    'testsrc2=size=320x180:rate=15', '-t', '4', '-an', '-c:v', 'libx264',
                    '-pix_fmt', 'yuv420p', str(source)], check=True, timeout=30)
    video = output / 'annotated.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(source), '-c', 'copy',
                    str(video)], check=True, timeout=30)
    (output / 'masks.jsonl').write_text('')
    result = {'video_path': str(source), 'output_dir': str(output), 'output_video': str(video),
              'prompts': ['dog'], 'frames': 60, 'fps': 15, 'source_fps': 15,
              'source_duration_seconds': 4, 'start_seconds': 0, 'duration_seconds': 4,
              'output_width': 320, 'output_height': 180, 'tracking': True,
              'track_frame_counts': {'1': 60}, 'track_count': 1,
              'detections_by_prompt': {'dog': 60}, 'warning': 'Human review required.'}
    panel = ai.AIChatPanel(window)
    yield window, panel, result
    for viewer in list(panel.review_windows):
        viewer.close()
    window.close()
    window.deleteLater()


def test_result_autoplays_and_starts_motion_detection(qapp, playable_result, monkeypatch):
    from PySide6.QtMultimedia import QMediaPlayer
    from PySide6.QtWidgets import QMessageBox
    from boris.animal_label_review import AnimalLabelReview
    window, panel, result = playable_result
    started = []

    def suggest(viewer, confirm=True, auto_details=False):
        started.append((confirm, auto_details))
        return 'Preparing local crops.'

    monkeypatch.setattr(AnimalLabelReview, 'suggest_behaviors', suggest)
    viewer = panel.present_segmentation_result(result)
    assert viewer.isVisible()
    assert viewer.findChild(QMessageBox) is None
    spin(qapp, lambda: viewer.video.videoSink().videoFrame().isValid())
    assert viewer.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
    assert viewer.player.source().toLocalFile() == result['output_video']
    assert started == [(False, True)]
    assert viewer.hint.text() == 'Preparing local crops.'
    assert len(panel.segmentation_results) == panel.result_picker.count() == 1
    assert not window.observationId
    obs = window.pj[cfg.OBSERVATIONS][viewer.session.oid]
    assert obs[cfg.FILE] == {'1': [result['video_path']]}
    assert not obs[cfg.EVENTS]


def test_motion_detection_without_api_key_keeps_playback(qapp, playable_result, monkeypatch):
    window, panel, result = playable_result
    ai.execute_tool('add_behavior', {'code': 'walk', 'type': cfg.STATE_EVENT, 'description': 'Walking'}, window.pj)
    panel.api_key_input.clear()
    viewer = panel.present_segmentation_result(result)
    assert viewer.hint.text() == 'Enter an OpenRouter API key in the AI panel first.'
    position = viewer.player.position()
    spin(qapp, lambda: viewer.player.position() > position)
    assert not viewer.action_process and not viewer.suggest_worker


def test_unsaved_project_still_plays_result(qapp, playable_result, monkeypatch):
    from PySide6.QtMultimedia import QMediaPlayer
    window, panel, result = playable_result
    window.projectFileName = ''
    save_requests = []
    monkeypatch.setattr(window, 'save_project_activated', lambda: save_requests.append(True), raising=False)
    viewer = panel.present_segmentation_result(result)
    try:
        spin(qapp, lambda: viewer.video.videoSink().videoFrame().isValid())
        assert save_requests == [True]
        assert viewer.hint.text() == 'Save the BORIS project to run animal motion detection.'
        assert viewer.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
    finally:
        viewer.close()


def test_unsaved_project_can_save_and_start_motion(qapp, playable_result, monkeypatch):
    from boris.animal_label_review import AnimalLabelReview
    window, panel, result = playable_result
    saved_path = window.projectFileName
    window.projectFileName = ''
    started = []
    monkeypatch.setattr(window, 'save_project_activated',
                        lambda: setattr(window, 'projectFileName', saved_path), raising=False)
    monkeypatch.setattr(AnimalLabelReview, 'suggest_behaviors',
                        lambda viewer, confirm=True, auto_details=False: started.append((confirm, auto_details)) or 'Preparing crops.')
    viewer = panel.present_segmentation_result(result)
    assert started == [(False, True)]
    target = panel.review_windows[0]
    position = target.player.position()
    spin(qapp, lambda: target.player.position() > position)
    assert len(panel.segmentation_results) == panel.result_picker.count() == 1
    assert window.projectFileName == saved_path
    assert target.isVisible()


def test_suggestions_are_shown_in_a_table(qapp, playable_result):
    window, panel, result = playable_result
    result['result_id'] = Path(result['output_dir']).name
    panel.segmentation_results.append(result)
    viewer = panel._review_result(0)
    try:
        viewer._auto_details = True
        actions = Path(result['output_dir']) / 'actions'
        actions.mkdir()
        samples = [{'track_id': 1, 'behavior': 'walk', 'source_time': t, 'description': 'animal moving',
                    'image': '', 'thumb': '', 'input_tokens': 1, 'output_tokens': 1, 'cost': 0.0}
                   for t in (0, 1, 2)]
        manifest = {'output_dir': str(actions), 'sample_seconds': 1, 'track_ids': [1], 'samples': samples}
        viewer._suggestions_done(samples, manifest, [{'code': 'walk', 'type': cfg.STATE_EVENT}], 'test-model')
        assert viewer.details is not None and viewer.details.isVisible()
        assert viewer.details.table.rowCount() == 1
        headers = [viewer.details.table.horizontalHeaderItem(i).text() for i in range(6)]
        assert headers == ['Animal (track)', 'Subject', 'Suggested behavior', 'Start (s)', 'End (s)', 'Status']
        assert viewer.details.table.item(0, 2).text() == 'walk'
        assert viewer.details.table.item(0, 5).text() == 'pending'
    finally:
        viewer.close()


def test_observation_button_auto_opens_playing_result(qapp, playable_result, monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox
    from boris import config_file, gui_utilities, observation, observation_operations, segmentation
    monkeypatch.setattr(config_file, 'save', lambda *args: None)
    monkeypatch.setattr(gui_utilities, 'save_geometry', lambda *args: None)
    window, old_panel, result = playable_result
    monkeypatch.setenv('BORIS_AI_SKIP_PROJECT_SETUP', '1')
    monkeypatch.setattr(sys, 'argv', ['boris'])
    monkeypatch.setattr(sys, 'excepthook', sys.excepthook)
    from boris.core import MainWindow
    main = MainWindow('ffmpeg')
    main.MPV_IPC_MODE = True
    main.pj = copy.deepcopy(window.pj)
    main.project = True
    main.projectFileName = window.projectFileName
    panel = main.dock_ai_assistant.widget()
    original_exec = observation.Observation.exec

    def prepare_dialog(dialog):
        dialog.rb_media_files.setChecked(True)
        dialog.leObservationId.setText('animal_observation')
        dialog.add_media('media abs path|with absolute path')
        assert dialog.pbStartSegmentation.isEnabled()
        QTimer.singleShot(100, dialog, dialog.pbStartSegmentation.click)
        QTimer.singleShot(10000, dialog, dialog.reject)
        rv = original_exec(dialog)
        assert rv == 1, (rv, dialog.state, getattr(dialog, 'segmentation_result', None))
        assert dialog.segmentation_result['output_video'] == result['output_video']
        return rv

    monkeypatch.setattr(observation.Observation, 'exec', prepare_dialog)
    monkeypatch.setattr(QFileDialog, 'getOpenFileNames', lambda *args, **kwargs: ([result['video_path']], ''))
    monkeypatch.setattr(segmentation, 'check_inference_runtime', lambda: (True, ''))
    monkeypatch.setattr(segmentation.SegmentationController, 'start',
                        lambda controller: QTimer.singleShot(0, controller, lambda: controller._done(result.copy())))
    monkeypatch.setattr(QInputDialog, 'getText', lambda *args, **kwargs: ('dog', True))
    monkeypatch.setattr(QInputDialog, 'getDouble', lambda *args, **kwargs: (.15, True))
    monkeypatch.setattr(QMessageBox, 'question', lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    from boris.animal_label_review import AnimalLabelReview
    started = []
    monkeypatch.setattr(AnimalLabelReview, 'suggest_behaviors',
                        lambda viewer, confirm=True, auto_details=False: started.append((confirm, auto_details)) or 'Preparing crops.')
    main.show()
    try:
        observation_operations.new_observation(main)
        spin(qapp, lambda: bool(panel.review_windows))
        viewer = panel.review_windows[0]
        spin(qapp, lambda: viewer.video.videoSink().videoFrame().isValid())
        assert main.dock_ai_assistant.isVisible() and viewer.isVisible()
        assert viewer.findChild(QMessageBox) is None
        assert started == [(False, True)]
        assert viewer.player.source().toLocalFile() == result['output_video']
        assert viewer.grab().save(str(Path(result['output_dir']) / 'autoplay-review.png'))
        position = viewer.player.position()
        spin(qapp, lambda: viewer.player.position() > position)
        saved = json.loads(Path(main.projectFileName).read_text())
        assert list(saved[cfg.OBSERVATIONS]) == ['animal_observation']
        media = saved[cfg.OBSERVATIONS]['animal_observation'][cfg.FILE]
        assert media['1'] == [result['video_path']]
        assert all(not files for player, files in media.items() if player != '1')
        assert not main.observationId
    finally:
        for viewer in list(panel.review_windows):
            viewer.close()
        main.projectChanged = False
        main.close()
        main.deleteLater()
