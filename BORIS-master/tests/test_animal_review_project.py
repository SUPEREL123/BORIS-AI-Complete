import copy
import json
from pathlib import Path

import pytest
from PySide6.QtWidgets import QMainWindow
from boris import config as cfg
from boris.animal_review_project import ReviewSession, REVIEW_KEY, write_project
from boris.animal_project_setup import ProjectSetup
from boris.animal_label_review import FrameMasks


def setup_session(tmp_path):
    from boris.ai_assistant import execute_tool
    w=QMainWindow();w.pj=copy.deepcopy(cfg.EMPTY_PROJECT);w.project=True;w.observationId=''
    execute_tool('create_project',{'project_name':'Animals'},w.pj)
    w.projectFileName=str(tmp_path/'study.boris');write_project(w.projectFileName,w.pj)
    source=tmp_path/'source.mp4';source.touch()
    output=tmp_path/'run';output.mkdir()
    result={'result_id':'run','video_path':str(source),'output_dir':str(output),'output_video':str(output/'annotated.mp4'),
        'prompts':['elephant'],'frames':60,'fps':15,'source_fps':30,'source_duration_seconds':100,'start_seconds':10,'duration_seconds':4,
        'output_width':960,'output_height':540,'tracking':True,'track_frame_counts':{'3':60,'7':20}}
    return w,ReviewSession(w,result)


def test_native_labels_assignments_survive_reload_and_undo(qapp,tmp_path):
    w,s=setup_session(tmp_path)
    s.add_subject('Elephant_A');s.assign(3,'Elephant_A');s.assign(7,'Elephant_A')
    s.add_behavior('walk',cfg.STATE_EVENT);s.add_behavior('trumpet',cfg.POINT_EVENT)
    s.save_label(3,'walk',11,12)
    s.save_label(7,'trumpet',13)
    stored=json.loads(Path(w.projectFileName).read_text())
    obs=stored[cfg.OBSERVATIONS][s.oid]
    assert [r[:4] for r in obs[cfg.EVENTS]]==[[11,'Elephant_A','walk',''],[12,'Elephant_A','walk',''],[13,'Elephant_A','trumpet','']]
    assert [r[5] for r in obs[cfg.EVENTS]]==[330,360,390]
    assert obs[REVIEW_KEY]['run']['track_subjects']=={'3':'Elephant_A','7':'Elephant_A'}
    assert obs[cfg.FILE]=={'1':[s.result['video_path']]}
    assert obs[cfg.TIME_OFFSET]==0
    # New in-memory instance simulates reopening the saved project.
    w.pj=stored
    reopened=ReviewSession(w,s.result)
    assert reopened.record['track_subjects']['3']=='Elephant_A'
    assert reopened.export_job('Elephant_A',True)['track_ids']==[3,7]
    reopened.undo_last()
    assert len(w.pj[cfg.OBSERVATIONS][s.oid][cfg.EVENTS])==2
    reopened.undo_last()
    assert not w.pj[cfg.OBSERVATIONS][s.oid][cfg.EVENTS]
    w.close()


def test_invalid_overlapping_or_stale_edits_do_not_change_project(qapp,tmp_path,monkeypatch):
    w,s=setup_session(tmp_path)
    s.add_subject('A');s.assign(3,'A');s.add_behavior('walk',cfg.STATE_EVENT)
    for args in [(3,'walk',11,None),(3,'walk',11,11),(3,'walk',9,12),(3,'walk',11,float('nan')),(7,'walk',11,12)]:
        with pytest.raises(ValueError): s.save_label(*args)
    s.save_label(3,'walk',11,12)
    before=copy.deepcopy(w.pj)
    with pytest.raises(ValueError,match='overlaps'):s.save_label(3,'walk',11.5,13)
    assert w.pj==before
    import boris.animal_review_project as module
    monkeypatch.setattr(module,'write_project',lambda *a,**k:(_ for _ in ()).throw(OSError('disk full')))
    with pytest.raises(OSError):s.assign(7,'A')
    assert w.pj==before
    w.pj=copy.deepcopy(w.pj)
    with pytest.raises(ValueError,match='project changed'):s.assign(7,'A')
    w.close()


def test_setup_creates_saved_project_and_does_not_overwrite(qapp,tmp_path):
    w=QMainWindow()
    def load(path,changed,pj):
        w.pj=pj;w.projectFileName=path;w.project=True
    w.load_project=load
    dlg=ProjectSetup(w);dlg.name.setText('Study');dlg.path.setText(str(tmp_path/'study.boris'))
    dlg.subjects.setText('A, B');dlg.behaviors.setText('walking, resting');dlg.create()
    saved=Path(w.projectFileName).read_bytes()
    assert w.pj[cfg.PROJECT_NAME]=='Study'
    assert len(w.pj[cfg.SUBJECTS])==2 and len(w.pj[cfg.ETHOGRAM])==2
    again=ProjectSetup(w);again.path.setText(w.projectFileName);again.create()
    assert 'already exists' in again.error.text()
    assert Path(w.projectFileName).read_bytes()==saved
    dlg.close();again.close();w.close()


def test_click_selects_smallest_visible_mask_and_preserves_offsets(qapp,tmp_path):
    path=tmp_path/'masks.jsonl'
    path.write_text(json.dumps({'instances':[{'track_id':3,'polygon':[[0,0],[100,0],[100,100],[0,100]]},
        {'track_id':7,'polygon':[[10,10],[30,10],[30,30],[10,30]]}]})+'\n'+json.dumps({'instances':[]})+'\n')
    masks=FrameMasks(path)
    assert masks.pick(0,20,20)==7
    assert masks.pick(0,70,70)==3
    assert masks.pick(1,20,20) is None
    assert masks.pick(0,200,200) is None


def test_chat_does_not_send_before_project_setup(qapp,monkeypatch):
    from boris.ai_assistant import AIChatPanel
    from boris.animal_project_setup import ProjectSetup
    w=QMainWindow();w.pj=copy.deepcopy(cfg.EMPTY_PROJECT);w.project=False
    panel=AIChatPanel(w)
    monkeypatch.setattr(ProjectSetup,'exec',lambda self:0)
    sent=[]
    monkeypatch.setattr(panel,'_request_next',lambda:sent.append(True))
    panel.input.setPlainText('Segment elephants')
    panel._on_send()
    assert not sent
    assert panel.input.toPlainText()=='Segment elephants'
    assert 'Create or open' in panel.project_status.text()
    w.close()


def test_repeated_review_reuses_existing_window(qapp,monkeypatch):
    from boris.ai_assistant import AIChatPanel
    from types import SimpleNamespace
    w=QMainWindow();w.pj=copy.deepcopy(cfg.EMPTY_PROJECT)
    panel=AIChatPanel(w);calls=[]
    viewer=SimpleNamespace(result={'result_id':'run'},session=SimpleNamespace(check=lambda:calls.append('check')),
        pending_state=None,refresh=lambda:calls.append('refresh'),show=lambda:calls.append('show'),
        raise_=lambda:None,activateWindow=lambda:None)
    panel.segmentation_results=[{'result_id':'run'}];panel.review_windows=[viewer]
    panel._review_result(0)
    assert calls==['check','refresh','show']
    assert panel.review_windows==[viewer]
    w.close()
