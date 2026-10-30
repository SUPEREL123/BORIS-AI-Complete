import copy
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PySide6.QtWidgets import QMainWindow
from boris import config as cfg
from boris import ai_assistant as ai


def test_project_tools_are_atomic_and_preserve_existing_work():
    pj = copy.deepcopy(cfg.EMPTY_PROJECT)
    before = copy.deepcopy(pj)
    with pytest.raises((ValueError, KeyError)):
        ai.execute_tool('create_project', {'project_name': 'Test', 'behaviors': [{'code': 'eat'}]}, pj)
    assert pj == before
    ai.execute_tool('create_project', {'project_name': 'Elephants', 'subjects': [{'name': 'E1'}],
                    'behaviors': [{'code': 'walk', 'type': 'State event', 'description': 'Walking'}]}, pj)
    before = copy.deepcopy(pj)
    with pytest.raises(ValueError, match='already loaded'):
        ai.execute_tool('create_project', {'project_name': 'Overwrite'}, pj)
    assert pj == before
    ai.execute_tool('add_observation', {'observation_id': 'session'}, pj)
    with pytest.raises(ValueError, match='Unknown subject'):
        ai.execute_tool('log_event', {'observation_id': 'session', 'time': 1, 'behavior_code': 'walk', 'subject': 'missing'}, pj)
    for t in [float('nan'), float('inf'), -1]:
        with pytest.raises(ValueError):
            ai.execute_tool('log_event', {'observation_id': 'session', 'time': t, 'behavior_code': 'walk'}, pj)
    for t in [3, 1]:
        ai.execute_tool('log_event', {'observation_id': 'session', 'time': t, 'behavior_code': 'walk', 'subject': 'E1'}, pj)
    assert [x[0] for x in pj[cfg.OBSERVATIONS]['session'][cfg.EVENTS]] == [1, 3]
    with pytest.raises(ValueError, match='referenced'):
        ai.execute_tool('remove_behavior', {'code': 'walk'}, pj)


def test_missing_key_and_invalid_provider_response(monkeypatch):
    with pytest.raises(ValueError, match='API key'):
        ai.request_chat([], ai.OPENROUTER_URL, 'model', '')


def test_chat_runs_multiple_tool_rounds_and_supplies_context(qapp, monkeypatch):
    requests = []
    replies = [
        {'role': 'assistant', 'content': None, 'tool_calls': [{'id': '1', 'type': 'function', 'function':
          {'name': 'add_subject', 'arguments': '{"name":"Elephant_1"}'}}]},
        {'role': 'assistant', 'content': None, 'tool_calls': [{'id': '2', 'type': 'function', 'function':
          {'name': 'add_behavior', 'arguments': '{"code":"walk","type":"State event","description":"Walking"}'}}]},
        {'role': 'assistant', 'content': 'Added Elephant_1 and walking.'},
    ]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            body = json.dumps({'choices': [{'message': replies.pop(0)}]}).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(body)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    monkeypatch.setattr(ai, 'OPENROUTER_URL', f'http://127.0.0.1:{server.server_port}/chat/completions')
    window = QMainWindow(); window.pj = copy.deepcopy(cfg.EMPTY_PROJECT); window.observationId = ''
    panel = ai.AIChatPanel(window)
    monkeypatch.setattr(panel, 'ensure_project', lambda:True)
    panel.api_key_input.setText('test-key')
    monkeypatch.setattr(panel, '_show_project_in_gui', lambda: None)
    try:
        panel.input.setPlainText('Add an elephant subject and walking state behavior')
        panel._on_send()
        deadline = time.monotonic() + 10
        while (panel._busy or panel._workers) and time.monotonic() < deadline:
            qapp.processEvents(); time.sleep(.01)
        assert not panel._busy and not panel._workers
        assert len(requests) == 3
        assert window.pj[cfg.SUBJECTS]['0']['name'] == 'Elephant_1'
        assert window.pj[cfg.ETHOGRAM]['0']['code'] == 'walk'
        assert 'Elephant_1' in requests[-1]['messages'][1]['content']
        assert [m['role'] for m in requests[-1]['messages']].count('tool') == 2
        assert panel.send_btn.isEnabled()
    finally:
        server.shutdown(); server.server_close(); window.close()


def test_malformed_tool_and_stale_project_return_tool_results(qapp, monkeypatch):
    window = QMainWindow(); window.pj = copy.deepcopy(cfg.EMPTY_PROJECT)
    panel = ai.AIChatPanel(window)
    panel._project_ref = window.pj; panel._project_snapshot = copy.deepcopy(window.pj)
    monkeypatch.setattr(panel, '_request_next', lambda: None)
    panel._on_reply({'role':'assistant','tool_calls':[{'id':'bad','function':{'name':'add_subject','arguments':'not JSON'}}]})
    assert panel.messages[-1]['role'] == 'tool' and 'Error' in panel.messages[-1]['content']
    window.pj[cfg.PROJECT_NAME] = 'Changed during request'
    panel._on_reply({'role':'assistant','tool_calls':[{'id':'stale','function':{'name':'add_subject','arguments':'{"name":"E1"}'}}]})
    assert 'Project changed' in panel.messages[-1]['content']
    assert not window.pj[cfg.SUBJECTS]
    window.close()
