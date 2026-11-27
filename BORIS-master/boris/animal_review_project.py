"""Persist human-reviewed identities and ordinary BORIS events in a saved project."""
import copy
import gzip
import json
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path

from . import config as cfg

REVIEW_KEY = 'ai animal reviews'


def write_project(path, data, exclusive=False):
    """Use a sibling temp file so a failed save cannot truncate the project."""
    from .utilities import decimal_default
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(data, default=decimal_default, ensure_ascii=False, indent=2).encode()
    if str(path).endswith('.gz'):
        encoded = gzip.compress(encoded)
    if exclusive:
        with path.open('xb') as f:
            f.write(encoded)
        return
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def require_project(window):
    if not getattr(window, 'project', False) or not getattr(window, 'projectFileName', '') or not Path(window.projectFileName).is_file():
        raise ValueError('Create or open and save a BORIS project first.')
    if getattr(window, 'observationId', ''):
        raise ValueError('Close the active BORIS observation before using the animal-labeling window.')


def persist(window, candidate):
    require_project(window)
    write_project(window.projectFileName, candidate)
    window.pj.clear()
    window.pj.update(candidate)
    window.projectChanged = False
    from . import menu_options
    if hasattr(window, 'load_behaviors_in_twEthogram'):
        window.load_behaviors_in_twEthogram([b['code'] for b in window.pj[cfg.ETHOGRAM].values()])
        window.load_subjects_in_twSubjects([s['name'] for s in window.pj[cfg.SUBJECTS].values()])
        menu_options.update_menu(window)


def attach_result(window, result):
    """Link segmentation to an unambiguous source observation; never replace media."""
    require_project(window)
    from .project_functions import full_path
    candidate = copy.deepcopy(window.pj)
    source = Path(result['video_path']).resolve()
    matches = []
    for oid, obs in candidate[cfg.OBSERVATIONS].items():
        files = [p for group in obs.get(cfg.FILE, {}).values() for p in group]
        if obs.get(cfg.TYPE) == cfg.MEDIA and len(files) == 1 and Path(full_path(files[0], window.projectFileName)).resolve() == source and not float(obs.get(cfg.TIME_OFFSET, 0)) and not obs.get(cfg.MEDIA_CREATION_DATE_AS_OFFSET,False):
            matches.append(oid)
    # A new source observation avoids changing timestamps of multi-media/offset observations.
    oid = matches[0] if len(matches) == 1 else source.stem
    if len(matches) != 1:
        base = oid
        n = 1
        while oid in candidate[cfg.OBSERVATIONS]:
            n += 1
            oid = f'{base}_{n}'
        media = str(source)
        candidate[cfg.OBSERVATIONS][oid] = {
            cfg.TYPE: cfg.MEDIA, cfg.DESCRIPTION: 'Animal segmentation and human review',
            cfg.FILE: {'1': [media]}, cfg.MEDIA_INFO: {
                cfg.LENGTH: {media: result['source_duration_seconds']},
                cfg.FPS: {media: result.get('source_fps', result['fps'])},
                cfg.HAS_AUDIO: {media: result.get('source_has_audio', False)}, cfg.HAS_VIDEO: {media: True},
            }, cfg.TIME_OFFSET: 0, cfg.EVENTS: [], 'date': datetime.now().isoformat(timespec='seconds'),
            cfg.OBSERVATION_TIME_INTERVAL: [0, 0], cfg.INDEPENDENT_VARIABLES: {},
        }
    obs = candidate[cfg.OBSERVATIONS][oid]
    rid = result['result_id']
    existing = obs.setdefault(REVIEW_KEY, {}).get(rid)
    if existing is None:
        obs[REVIEW_KEY][rid] = {'result': copy.deepcopy(result), 'track_subjects': {}, 'human_labels': []}
    persist(window, candidate)
    return oid


class ReviewSession:
    def __init__(self, window, result):
        self.window = window
        require_project(window)
        self.project = window.pj
        self.project_path = str(Path(window.projectFileName).resolve())
        self.result = result
        self.rid = result['result_id']
        self.oid = attach_result(window, result)

    def check(self):
        require_project(self.window)
        if self.window.pj is not self.project or str(Path(self.window.projectFileName).resolve()) != self.project_path:
            raise ValueError('The project changed. Reopen this review from the current project.')
        obs = self.window.pj.get(cfg.OBSERVATIONS, {}).get(self.oid, {})
        if self.rid not in obs.get(REVIEW_KEY, {}):
            raise ValueError('This result is no longer linked to the project.')

    @property
    def record(self):
        self.check()
        return self.window.pj[cfg.OBSERVATIONS][self.oid][REVIEW_KEY][self.rid]

    def assign(self, track_id, subject):
        self.check()
        if subject not in {s['name'] for s in self.window.pj[cfg.SUBJECTS].values()}:
            raise ValueError('Choose an existing BORIS subject first.')
        if str(track_id) not in {str(t) for t in self.result.get('track_frame_counts', {})}:
            raise ValueError('Choose a track ID present in this result.')
        candidate = copy.deepcopy(self.window.pj)
        candidate[cfg.OBSERVATIONS][self.oid][REVIEW_KEY][self.rid]['track_subjects'][str(track_id)] = subject
        persist(self.window, candidate)

    def add_subject(self, name):
        from .ai_assistant import execute_tool
        self.check()
        candidate = copy.deepcopy(self.window.pj)
        execute_tool('add_subject', {'name': name.strip()}, candidate)
        persist(self.window, candidate)

    def add_behavior(self, code, kind):
        from .ai_assistant import execute_tool
        self.check()
        candidate = copy.deepcopy(self.window.pj)
        execute_tool('add_behavior', {'code': code.strip(), 'type': kind, 'description': code.strip()}, candidate)
        persist(self.window, candidate)

    def save_label(self, track_id, behavior, start, end=None, suggestion=None):
        """Commit paired state boundaries together so no half-state reaches disk."""
        self.check()
        tid = str(track_id)
        subject = self.record['track_subjects'].get(tid)
        if subject and subject not in {s['name'] for s in self.window.pj[cfg.SUBJECTS].values()}:
            raise ValueError('The assigned subject no longer exists in this project.')
        if not subject:
            raise ValueError('Assign the selected track to a subject before labeling.')
        entry = next((b for b in self.window.pj[cfg.ETHOGRAM].values() if b['code'] == behavior), None)
        if not entry:
            raise ValueError('Choose a behavior from the ethogram.')
        if entry.get('modifiers'):
            raise ValueError('This behavior uses modifiers. Code it in the standard BORIS observation editor.')
        is_state = entry['type'] == cfg.STATE_EVENT
        if entry['type'] not in (cfg.STATE_EVENT, cfg.POINT_EVENT):
            raise ValueError('Use a simple Point event or State event in this reviewer.')
        if is_state and (end is None or end <= start):
            raise ValueError('A state label needs a stop time later than its start.')
        if not is_state and end is not None:
            raise ValueError('Point events have only one timestamp.')
        times = [start, end] if is_state else [start]
        lo = self.result.get('start_seconds', 0)
        hi = min(lo + self.result['duration_seconds'], self.result['source_duration_seconds'])
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or not lo <= t <= hi + .001 for t in times):
            raise ValueError('Label times must fall within the reviewed source interval.')
        candidate = copy.deepcopy(self.window.pj)
        obs = candidate[cfg.OBSERVATIONS][self.oid]
        events = obs[cfg.EVENTS]
        matching = sorted(float(e[0]) for e in events if e[1] == subject and e[2] == behavior)
        if is_state:
            if len(matching) % 2:
                raise ValueError('This subject/behavior already has an unpaired state. Resolve it in BORIS first.')
            for a, b in zip(matching[::2], matching[1::2]):
                if start <= b and end >= a:
                    raise ValueError('This state overlaps an existing interval for the subject and behavior.')
        rounded = [round(t, 3) for t in times]
        if is_state and rounded[1] <= rounded[0]:
            raise ValueError('Choose a longer interval (at least one millisecond).')
        record = obs[REVIEW_KEY][self.rid]
        comment = f'Human label; YOLOE track {tid}; result {self.rid}'
        if suggestion is not None:
            run = record.get('ai_action_suggestions') or {}
            if not 0 <= suggestion < len(run.get('items', [])) or run['items'][suggestion]['status'] != 'pending':
                raise ValueError('That suggestion is no longer pending.')
            run['items'][suggestion]['status'] = 'accepted'
            comment = f"AI-suggested ({run['model']}), human-accepted; YOLOE track {tid}; result {self.rid}"
        for t in rounded:
            if any(abs(float(e[0])-t) < .0005 and e[1] == subject and e[2] == behavior for e in events):
                raise ValueError('That event is already labeled.')
            events.append([t, subject, behavior, '', comment, round(t * self.result.get('source_fps', self.result['fps']))])
        events.sort(key=lambda e: float(e[0]))
        label = {'subject': subject, 'track_id': tid, 'behavior': behavior, 'start': rounded[0], 'end': rounded[-1] if is_state else None, 'comment': comment}
        if suggestion is not None:
            label['suggestion'] = [record['ai_action_suggestions']['run_id'], suggestion]
        record['human_labels'].append(label)
        persist(self.window, candidate)
        return subject

    def store_suggestions(self, run):
        self.check()
        candidate = copy.deepcopy(self.window.pj)
        candidate[cfg.OBSERVATIONS][self.oid][REVIEW_KEY][self.rid]['ai_action_suggestions'] = run
        persist(self.window, candidate)

    def accept_suggestion(self, index):
        item = (self.record.get('ai_action_suggestions') or {}).get('items', [])[index]
        if item['status'] == 'unknown':
            raise ValueError('The model could not match this to the ethogram. Label it manually if needed.')
        if item['status'] != 'pending':
            raise ValueError('That suggestion is no longer pending.')
        return self.save_label(item['track_id'], item['behavior'], item['start'], item['end'], suggestion=index)

    def reject_suggestion(self, index):
        self.check()
        candidate = copy.deepcopy(self.window.pj)
        item = candidate[cfg.OBSERVATIONS][self.oid][REVIEW_KEY][self.rid]['ai_action_suggestions']['items'][index]
        if item['status'] not in ('pending', 'unknown'):
            raise ValueError('Only pending suggestions can be rejected.')
        item['status'] = 'rejected'
        persist(self.window, candidate)

    def undo_last(self):
        self.check()
        candidate = copy.deepcopy(self.window.pj)
        obs = candidate[cfg.OBSERVATIONS][self.oid]
        record = obs[REVIEW_KEY][self.rid]
        labels = record['human_labels']
        if not labels:
            raise ValueError('No labels from this review to undo.')
        label = labels.pop()
        times = [label['start']] + ([label['end']] if label['end'] is not None else [])
        comment = label.get('comment', f"Human label; YOLOE track {label['track_id']}; result {self.rid}")
        rows = [e for e in obs[cfg.EVENTS] if e[1] == label['subject'] and e[2] == label['behavior'] and e[4] == comment and any(abs(float(e[0])-t)<.0005 for t in times)]
        if len(rows) != len(times):
            raise ValueError('This label was edited elsewhere. Use the BORIS event editor to change it.')
        for row in rows:
            obs[cfg.EVENTS].remove(row)
        run = record.get('ai_action_suggestions') or {}
        if label.get('suggestion') and label['suggestion'][0] == run.get('run_id'):
            run['items'][label['suggestion'][1]]['status'] = 'pending'
        persist(self.window,candidate)

    def export_job(self, subject, masked=False):
        import uuid
        self.check()
        ids = [int(t) for t, name in self.record['track_subjects'].items() if name == subject]
        if not ids:
            raise ValueError('Assign one or more tracks to this subject before exporting.')
        return {'operation':'extract', 'result': copy.deepcopy(self.result), 'subject':subject, 'track_ids':ids,
                'masked':masked, 'output_dir':str(Path(self.result['output_dir'])/'individuals'/uuid.uuid4().hex)}

    def action_job(self, max_crops=200):
        """Assigned tracks if any, else every track; crops stay local in the result folder."""
        import uuid
        self.check()
        ids = sorted({int(t) for t in self.record['track_subjects']} or {int(t) for t in self.result.get('track_frame_counts', {})})
        if not ids:
            raise ValueError('This result has no track IDs to describe. Re-run segmentation with tracking on.')
        return {'operation':'action_crops', 'result': copy.deepcopy(self.result), 'track_ids':ids, 'sample_seconds':1,
                'max_crops':max_crops, 'output_dir':str(Path(self.result['output_dir'])/'actions'/uuid.uuid4().hex)}
