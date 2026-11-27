import io
import json
import subprocess
import time
import urllib.error

import pytest
from PySide6.QtWidgets import QLineEdit, QWidget
from boris import animal_actions as aa
from boris import config as cfg
from tests.test_animal_review_project import setup_session

BEHAVIORS = [{'code':'walk','type':cfg.STATE_EVENT,'description':'moving legs'},{'code':'trumpet','type':cfg.POINT_EVENT,'description':''}]


def test_reply_parsing_is_limited_to_ethogram():
    codes = ['walk','trumpet']
    assert aa.parse_reply('```json\n{"behavior": "Walk", "description": "elephant walking"}\n```', codes) == ('walk','elephant walking')
    assert aa.parse_reply('{"behavior": "flying"}', codes)[0] == aa.UNKNOWN
    assert aa.parse_reply('elephant trumpet', codes)[0] == 'trumpet'
    assert aa.parse_reply('walk or trumpet?', codes)[0] == aa.UNKNOWN
    assert aa.parse_reply(None, codes)[0] == aa.UNKNOWN
    prompt = aa.build_prompt('elephant', BEHAVIORS)
    assert 'walk: moving legs' in prompt and 'trumpet: trumpet' in prompt and aa.UNKNOWN in prompt
    assert [b['code'] for b in aa.behavior_choices({'0':{'code':'a','type':cfg.STATE_EVENT,'modifiers':{'x':1}},
        '1':{'code':'b','type':cfg.POINT_EVENT,'modifiers':{}}})] == ['b']


def test_merge_intervals_per_track():
    s = lambda tid,t,b: {'track_id':tid,'source_time':t,'behavior':b,'description':b}
    samples = [s(3,10,'walk'),s(3,11,'walk'),s(3,12,'walk'),s(3,15,'walk'),s(3,16,'unknown'),
               s(7,10,'trumpet'),s(7,11,'trumpet'),s(7,12,None),s(7,13.5,'walk')]
    items = aa.merge_intervals(samples,{'walk':cfg.STATE_EVENT,'trumpet':cfg.POINT_EVENT},1,10,15.5)
    got = [(i['track_id'],i['behavior'],i['start'],i['end'],i['status']) for i in items]
    assert got == [(3,'walk',10,13,'pending'),(7,'trumpet',10,None,'pending'),(7,'walk',13.5,14.5,'pending'),
                   (3,'walk',15,15.5,'pending'),(3,'unknown',16,None,'unknown')]


class FakeResponse(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self,*a): pass


def test_describe_sample_retries_and_reports_cost(tmp_path,monkeypatch):
    image = tmp_path/'crop.jpg'; image.write_bytes(b'jpg')
    sample = {'track_id':3,'label':'elephant','source_time':10,'image':str(image)}
    calls = []
    monkeypatch.setattr(aa.time,'sleep',lambda s:None)
    def opener(request,timeout):
        calls.append(json.loads(request.data))
        assert request.get_header('Authorization') == 'Bearer key'
        if len(calls) == 1:
            raise urllib.error.HTTPError(aa.VLM_URL,429,'',{},None)
        return FakeResponse(json.dumps({'choices':[{'message':{'content':'{"behavior":"walk","description":"elephant walking"}'}}],
                                        'usage':{'prompt_tokens':1000,'completion_tokens':10}}).encode())
    out = aa.describe_sample(sample,BEHAVIORS,aa.DEFAULT_VLM_MODEL,'key',opener=opener)
    assert len(calls) == 2 and out['behavior'] == 'walk' and out['input_tokens'] == 1000
    assert out['cost'] == pytest.approx(1000/1e6*.35+10/1e6*2.75)
    assert calls[0]['messages'][0]['content'][1]['image_url']['url'].startswith('data:image/jpeg;base64,')
    def denied(request,timeout): raise urllib.error.HTTPError(aa.VLM_URL,401,'',{},None)
    with pytest.raises(aa.FatalVLMError):
        aa.describe_sample(sample,BEHAVIORS,'other/model','key',opener=denied)


def store(s):
    s.add_subject('A');s.assign(3,'A')
    s.add_behavior('walk',cfg.STATE_EVENT);s.add_behavior('trumpet',cfg.POINT_EVENT)
    items = [{'track_id':3,'behavior':'walk','start':10.0,'end':12.0,'samples':2,'description':'','status':'pending'},
             {'track_id':3,'behavior':'trumpet','start':12.5,'end':None,'samples':1,'description':'','status':'pending'},
             {'track_id':7,'behavior':'unknown','start':11.0,'end':None,'samples':1,'description':'sleeping','status':'unknown'}]
    s.store_suggestions({'run_id':'r1','model':'m/x','samples':4,'cost':0,'items':items})


def test_accept_reject_and_undo_suggestions(qapp,tmp_path):
    w,s = setup_session(tmp_path)
    store(s)
    assert not w.pj[cfg.OBSERVATIONS][s.oid][cfg.EVENTS]  # Stored suggestions are not events.
    s.accept_suggestion(0)
    events = w.pj[cfg.OBSERVATIONS][s.oid][cfg.EVENTS]
    assert [e[:3] for e in events] == [[10.0,'A','walk'],[12.0,'A','walk']]
    assert events[0][4].startswith('AI-suggested (m/x), human-accepted; YOLOE track 3')
    with pytest.raises(ValueError,match='no longer pending'): s.accept_suggestion(0)
    with pytest.raises(ValueError,match='could not match'): s.accept_suggestion(2)
    s.reject_suggestion(1)
    with pytest.raises(ValueError,match='no longer pending'): s.accept_suggestion(1)
    s.undo_last()
    assert not w.pj[cfg.OBSERVATIONS][s.oid][cfg.EVENTS]
    assert [i['status'] for i in s.record['ai_action_suggestions']['items']] == ['pending','rejected','unknown']
    w.close()


def test_review_window_suggestion_flow(qapp,tmp_path,monkeypatch):
    import boris.animal_label_review as review
    w,s = setup_session(tmp_path)
    store(s)
    (tmp_path/'run'/'masks.jsonl').write_text('')
    crops = tmp_path/'run'/'actions'/'r2'; crops.mkdir(parents=True)
    class FakeProcess:
        def __init__(self,job,progress,done,failed,parent): self.job,self.done=job,done
        def launch(self):
            assert self.job['operation']=='action_crops' and self.job['track_ids']==[3]
            self.done({'samples':[{'track_id':3,'label':'elephant','source_time':t,'image':'','thumb':''} for t in (10,11)],
                       'sample_seconds':1,'track_ids':[3],'output_dir':str(crops)})
    monkeypatch.setattr(review,'SegmentationProcess',FakeProcess)
    monkeypatch.setattr(review,'describe_sample',lambda sample,b,m,k:{**sample,'behavior':'walk','description':'walking','input_tokens':5,'output_tokens':1,'cost':.001})
    panel = QWidget(); panel.parent_window = w; panel.api_key_input = QLineEdit('key')
    viewer = review.AnimalLabelReview(s.result,panel)
    try:
        run = viewer.session.record['ai_action_suggestions']
        assert viewer.details is None and not viewer.ai_card.isHidden()  # Details stay behind a button.
        assert viewer._current_suggestion('3', 10.5)[1]['behavior'] == 'walk'
        assert viewer._current_suggestion('3', 30) is None
        assert 'Preparing local crops' in viewer.suggest_behaviors(confirm=False)
        deadline = time.monotonic()+5
        while viewer.suggest_worker and time.monotonic()<deadline:
            qapp.processEvents(); time.sleep(.01)
        run = viewer.session.record['ai_action_suggestions']
        assert run['run_id']=='r2' and run['cost']==.002 and len(run['items'])==1
        assert (run['items'][0]['start'],run['items'][0]['end']) == (10,12)
        assert not w.pj[cfg.OBSERVATIONS][s.oid][cfg.EVENTS]
        assert viewer.suggest_info.text() == '1 to review · 0 accepted'
        details = viewer.open_details()
        assert details.table.rowCount() == 1
        details.table.selectRow(0)
        assert details.accept_btn.isEnabled()
        viewer.accept_rows(viewer.selected_suggestions())
        details.refresh()
        assert details.table.item(0,5).text() == 'accepted'
        assert len(w.pj[cfg.OBSERVATIONS][s.oid][cfg.EVENTS]) == 2
        assert json.loads((crops/'descriptions.json').read_text())[0]['behavior']=='walk'
        assert 'OpenRouter' in details.stats.text() or 'mistral' in details.stats.text()
        panel.api_key_input.setText('')
        with pytest.raises(ValueError,match='API key'): viewer.suggest_behaviors(confirm=False)
    finally:
        from PySide6.QtCore import QCoreApplication, QEvent
        viewer.close(); w.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_chat_tool_starts_suggestions_without_logging(qapp,monkeypatch):
    import copy
    from PySide6.QtWidgets import QMainWindow
    from boris.ai_assistant import AIChatPanel
    w=QMainWindow();w.pj=copy.deepcopy(cfg.EMPTY_PROJECT);w.observationId=''
    panel=AIChatPanel(w);panel.segmentation_results=[{'result_id':'run'}]
    panel._project_ref=w.pj;panel._project_snapshot=copy.deepcopy(w.pj)
    started=[];requests=[]
    viewer=type('V',(),{'suggest_behaviors':lambda self:started.append(1) or 'Preparing crops.'})()
    monkeypatch.setattr(panel,'_review_result',lambda i:viewer)
    monkeypatch.setattr(panel,'_request_next',lambda:requests.append(1))
    panel._on_reply({'role':'assistant','tool_calls':[{'id':'s','function':{'name':'suggest_animal_behaviors','arguments':'{}'}}]})
    assert started and requests
    assert 'Not logged' in panel.messages[-1]['content']
    w.close()


def test_runner_crops_original_frames(tmp_path):
    from boris import chat_segmentation as seg
    python = seg.inference_runtime()[0]
    if subprocess.run([python,'-c','import cv2'],capture_output=True).returncode:
        pytest.skip('inference environment has no OpenCV')
    video, run = tmp_path/'v.mp4', tmp_path/'run'
    run.mkdir()
    subprocess.run([python,'-c',f'''import cv2,numpy as np
w=cv2.VideoWriter({str(video)!r},cv2.VideoWriter_fourcc(*"mp4v"),30,(640,360))
for i in range(90):
    f=np.zeros((360,640,3),np.uint8); f[100:200,100:300]=(0,0,255); w.write(f)
w.release()'''],check=True)
    with (run/'masks.jsonl').open('w') as f:
        for i in range(45):
            poly=[[50,50],[150,50],[150,100],[50,100]]
            f.write(json.dumps({'output_frame':i,'source_frame':i*2,'source_time':i*2/30,'instances':[{'label':'box','track_id':1,'polygon':poly},{'label':'box','track_id':2,'polygon':poly}]})+'\n')
    result={'result_id':'run','video_path':str(video),'output_dir':str(run),'fps':15,'output_width':320,'output_height':180}
    job={'operation':'action_crops','result':result,'track_ids':[1],'sample_seconds':1,'max_crops':2,'output_dir':str(run/'actions'/'x')}
    out=subprocess.run([python,'-u',str(seg.Path(seg.__file__).with_name('chat_segmentation_runner.py'))],input=json.dumps(job)+'\n',capture_output=True,text=True,timeout=60)
    data=[json.loads(l[10:]) for l in out.stdout.splitlines() if l.startswith('BORIS_JOB ')]
    manifest=data[-1]['result']
    assert data[-1]['kind']=='result', out.stdout
    assert [s['track_id'] for s in manifest['samples']]==[1,1] and manifest['sample_seconds']==pytest.approx(23/15)
    head=open(manifest['samples'][0]['image'],'rb').read(4)
    assert head[:2]==b'\xff\xd8' and seg.Path(manifest['manifest']).is_file()
    # BORIS's Qt build lacks a JPEG plugin, so the thumbnail is a PNG.
    assert open(manifest['samples'][0]['thumb'],'rb').read(8) == b'\x89PNG\r\n\x1a\n'
