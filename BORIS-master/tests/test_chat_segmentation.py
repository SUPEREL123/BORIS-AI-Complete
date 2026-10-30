import copy
import json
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
    monkeypatch.setattr(panel, '_review_result', reviewed.append)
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
    assert not panel.segmentation_process and panel.review_btn.isEnabled()
    assert len(window.pj[cfg.OBSERVATIONS])==1  # Linked source, but no inferred behavior events.
    assert not next(iter(window.pj[cfg.OBSERVATIONS].values()))[cfg.EVENTS]
    window.close()
