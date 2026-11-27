"""V4-style behavior suggestions for tracked animals; never logged without human acceptance.

Imported both by the isolated runner (crops only, no credentials) and by the GUI (VLM calls).
"""
import base64
import json
import math
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

VLM_URL = 'https://openrouter.ai/api/v1/chat/completions'
DEFAULT_VLM_MODEL = 'mistralai/mistral-small-3.2-24b-instruct'
# USD per 1M tokens for the default model, as in V4; OpenRouter's reported cost is preferred.
PRICE_INPUT_PER_M = .35
PRICE_OUTPUT_PER_M = 2.75
UNKNOWN = 'unknown'


class FatalVLMError(ValueError):
    pass


def prepare_action_crops(job, emit, check_cancelled):
    """Crop each selected track from original frames at ~1 sample per second."""
    import cv2
    result = job['result']
    ids = {int(t) for t in job['track_ids']}
    records = Path(result['output_dir'])/'masks.jsonl'
    output = Path(job['output_dir'])
    output.mkdir(parents=True, exist_ok=False)
    fps = result['fps']
    step = max(1, round(fps*job.get('sample_seconds', 1)))
    emit('progress', percent=0, message='Selecting animal crops…')

    def candidates(step):
        with records.open() as f:
            for line in f:
                row = json.loads(line)
                if row['output_frame'] % step:
                    continue
                for item in row['instances']:
                    if item.get('track_id') in ids and len(item.get('polygon', [])) >= 3:
                        yield row, item

    count = sum(1 for _ in candidates(step))
    limit = job.get('max_crops', 200)
    if count > limit:
        step = math.ceil(step*count/limit)
        count = sum(1 for _ in candidates(step))
    if not count:
        raise ValueError('The selected tracks have no masks to describe.')
    cap = cv2.VideoCapture(result['video_path'])
    if not cap.isOpened():
        raise ValueError('Cannot open the original video.')
    samples = []
    current = None
    try:
        for row, item in candidates(step):
            check_cancelled()
            if current is None or current[0] != row['source_frame']:
                if round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != row['source_frame']:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, row['source_frame'])
                ok, frame = cap.read()
                if not ok:
                    raise ValueError('Source video changed or could not be decoded.')
                current = (row['source_frame'], frame)
            frame = current[1]
            sx, sy = frame.shape[1]/result['output_width'], frame.shape[0]/result['output_height']
            xs = [p[0]*sx for p in item['polygon']]
            ys = [p[1]*sy for p in item['polygon']]
            pad = .15*max(max(xs)-min(xs), max(ys)-min(ys))
            x0, y0 = max(0, int(min(xs)-pad)), max(0, int(min(ys)-pad))
            x1, y1 = min(frame.shape[1], math.ceil(max(xs)+pad)), min(frame.shape[0], math.ceil(max(ys)+pad))
            if x1-x0 < 16 or y1-y0 < 16:
                continue
            crop = frame[y0:y1, x0:x1]
            scale = min(1, 512/max(crop.shape[:2]))
            if scale < 1:
                crop = cv2.resize(crop, (max(1, int(crop.shape[1]*scale)), max(1, int(crop.shape[0]*scale))))
            image = output/f"t{item['track_id']}_f{row['output_frame']}.jpg"
            cv2.imwrite(str(image), crop, [cv2.IMWRITE_JPEG_QUALITY, 70])
            # Qt in the BORIS environment has no JPEG plugin; a small PNG feeds the review thumbnail.
            thumb = output/f"t{item['track_id']}_f{row['output_frame']}.png"
            cv2.imwrite(str(thumb), crop)
            samples.append({'track_id': item['track_id'], 'label': item.get('label', 'animal'),
                            'output_frame': row['output_frame'], 'source_time': round(row['source_time'], 3),
                            'image': str(image), 'thumb': str(thumb)})
            if len(samples) % 10 == 0:
                emit('progress', percent=min(95, round(len(samples)/count*95)), message=f'Cropped {len(samples)}/{count} animal samples')
    finally:
        cap.release()
    if not samples:
        raise ValueError('All selected masks were too small to describe.')
    manifest = output/'manifest.json'
    data = {'result_id': result['result_id'], 'track_ids': sorted(ids), 'sample_seconds': step/fps,
            'samples': samples, 'manifest': str(manifest), 'output_dir': str(output)}
    manifest.write_text(json.dumps(data, indent=2))
    emit('result', result=data)


def behavior_choices(ethogram):
    """Only simple Point/State behaviors can be accepted in the reviewer."""
    return [{'code': b['code'], 'type': b['type'], 'description': b.get('description', '')}
            for b in ethogram.values() if b['type'] in ('Point event', 'State event') and not b.get('modifiers')]


def build_prompt(label, behaviors):
    lines = '\n'.join(f"- {b['code']}: {b['description'] or b['code']}" for b in behaviors)
    return (f'The image is a crop of one tracked animal ({label}) from a video frame.\n'
            f'Which behavior from this ethogram is it doing?\n{lines}\n'
            f'If none fits, or you cannot tell from one frame, use "{UNKNOWN}".\n'
            'Reply with JSON only: {"behavior": "<code or unknown>", "description": "[animal] [action]"}')


def parse_reply(text, codes):
    """Map the model's reply onto an ethogram code; anything else becomes unknown."""
    text = (text or '').strip()
    by_lower = {c.lower(): c for c in codes}
    match = re.search(r'\{.*\}', text, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    behavior = str(data.get('behavior', '')).strip().lower()
    description = str(data.get('description') or text)[:200]
    if behavior in by_lower:
        return by_lower[behavior], description
    if not data:
        found = [c for c in codes if re.search(r'\b' + re.escape(c.lower()) + r'\b', text.lower())]
        if len(found) == 1:
            return found[0], description
    return UNKNOWN, description


def describe_sample(sample, behaviors, model, api_key, retries=3, opener=urllib.request.urlopen):
    image = base64.b64encode(Path(sample['image']).read_bytes()).decode()
    payload = {'model': model, 'max_tokens': 100, 'temperature': 0, 'usage': {'include': True},
               'messages': [{'role': 'user', 'content': [
                   {'type': 'text', 'text': build_prompt(sample['label'], behaviors)},
                   {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + image}}]}]}
    request = urllib.request.Request(VLM_URL, data=json.dumps(payload).encode(), method='POST',
                                     headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {api_key}'})
    for attempt in range(retries+1):
        try:
            with opener(request, timeout=60) as response:
                body = json.loads(response.read().decode())
            break
        except urllib.error.HTTPError as e:
            # Provider bodies are not echoed; they could contain user data.
            fatal = {401: 'API key rejected', 402: 'Provider account has insufficient credits', 404: 'Vision model not found'}
            if e.code in fatal:
                raise FatalVLMError(f'HTTP {e.code}: {fatal[e.code]}') from None
            if attempt == retries or e.code not in (408, 429, 500, 502, 503, 504):
                raise ValueError(f'HTTP {e.code}: vision request failed') from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries:
                raise ValueError('Vision request failed: network error') from None
        time.sleep(2**attempt)
    choices = body.get('choices') or [{}]
    behavior, description = parse_reply((choices[0].get('message') or {}).get('content'), [b['code'] for b in behaviors])
    usage = body.get('usage') or {}
    tokens_in, tokens_out = int(usage.get('prompt_tokens') or 0), int(usage.get('completion_tokens') or 0)
    cost = usage.get('cost')
    if cost is None and model == DEFAULT_VLM_MODEL:
        cost = tokens_in/1e6*PRICE_INPUT_PER_M + tokens_out/1e6*PRICE_OUTPUT_PER_M
    return {**sample, 'behavior': behavior, 'description': description,
            'input_tokens': tokens_in, 'output_tokens': tokens_out, 'cost': float(cost or 0)}


def merge_intervals(samples, kinds, sample_seconds, lo, hi):
    """Join consecutive same-behavior samples per track; a gap of more than ~1.5 samples splits a run."""
    items = []
    for tid in sorted({s['track_id'] for s in samples}):
        run = None
        for s in sorted((s for s in samples if s['track_id'] == tid and s.get('behavior')), key=lambda s: s['source_time']):
            if run and run['behavior'] == s['behavior'] and s['source_time']-run['last'] <= 1.5*sample_seconds+1e-6:
                run['last'] = s['source_time']
                run['samples'] += 1
                continue
            run = {'track_id': tid, 'behavior': s['behavior'], 'start': s['source_time'], 'last': s['source_time'],
                   'samples': 1, 'description': s.get('description', ''), 'image': s.get('image'), 'thumb': s.get('thumb')}
            items.append(run)
    for item in items:
        last = item.pop('last')
        if kinds.get(item['behavior']) == 'State event':
            item['end'] = round(min(hi, last+sample_seconds), 3)
            if item['end'] <= item['start']:
                item['end'] = round(item['start']+.001, 3)
        else:
            item['end'] = None
        item['start'] = round(max(lo, item['start']), 3)
        item['status'] = 'pending' if item['behavior'] != UNKNOWN else 'unknown'
    return sorted(items, key=lambda i: (i['start'], i['track_id']))
