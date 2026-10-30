"""Export reviewed individuals from original frames, not the annotated overlay."""
import json
import math
import subprocess
import time
from pathlib import Path


def extract_individual(job, emit, check_cancelled):
    import cv2
    import numpy as np
    result = job['result']
    ids = set(job['track_ids'])
    if not ids:
        raise ValueError('No assigned track IDs to extract.')
    records = Path(result['output_dir'])/'masks.jsonl'
    output = Path(job['output_dir'])
    output.mkdir(parents=True, exist_ok=False)
    emit('progress', percent=0, message='Preparing individual crop…')
    width, height = result['output_width'], result['output_height']
    max_w = max_h = 2
    found = False
    with records.open() as f:
        for line in f:
            check_cancelled()
            row = json.loads(line)
            points = [point for item in row['instances'] if item.get('track_id') in ids for point in item.get('polygon', [])]
            if points:
                found = True
                arr = np.asarray(points)
                max_w = max(max_w, math.ceil(arr[:,0].max()) - math.floor(arr[:,0].min()) + 12)
                max_h = max(max_h, math.ceil(arr[:,1].max()) - math.floor(arr[:,1].min()) + 12)
    if not found:
        raise ValueError('The selected tracks have no masks to extract.')
    canvas_w = max(2, min(width, max(64, math.ceil(max_w/2)*2)))
    canvas_h = max(2, min(height, max(64, math.ceil(max_h/2)*2)))
    raw = output/'partial.mp4'
    cap = cv2.VideoCapture(result['video_path'])
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'), result['fps'], (canvas_w,canvas_h))
    encoder = None
    if not writer.isOpened() or not cap.isOpened():
        writer.release(); cap.release()
        raise ValueError('Cannot open source or create individual video.')
    n = visible = 0
    try:
        with records.open() as f:
            for line in f:
                check_cancelled()
                row = json.loads(line)
                frame_idx = row['source_frame']
                if round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame_idx:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, source = cap.read()
                if not ok:
                    raise ValueError('Source video changed or could not be decoded.')
                source = cv2.resize(source, (width,height))
                mask = np.zeros((height,width), dtype=np.uint8)
                for item in row['instances']:
                    if item.get('track_id') in ids and len(item.get('polygon', [])) >= 3:
                        poly = np.rint(item['polygon']).astype(np.int32)
                        cv2.fillPoly(mask, [poly], 255)
                canvas = np.zeros((canvas_h,canvas_w,3), dtype=np.uint8)
                if mask.any():
                    visible += 1
                    ys,xs = np.nonzero(mask)
                    if job.get('masked'):
                        source = cv2.bitwise_and(source,source,mask=mask)
                    cx,cy = int((xs.min()+xs.max())/2),int((ys.min()+ys.max())/2)
                    left = max(0,min(width-canvas_w,cx-canvas_w//2))
                    top = max(0,min(height-canvas_h,cy-canvas_h//2))
                    canvas[:] = source[top:top+canvas_h,left:left+canvas_w]
                else:
                    cv2.putText(canvas,'Not visible',(5,canvas_h//2),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
                writer.write(canvas)
                n += 1
                if n % 5 == 0:
                    emit('progress',percent=min(90,round(n/result['frames']*90)),message=f'Extracting frame {n}/{result["frames"]}')
        writer.release()
        check_cancelled()
        target = output/'individual.mp4'
        with (output/'encoding.log').open('w') as log:
            encoder = subprocess.Popen(['ffmpeg','-y','-v','error','-i',str(raw),'-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','20','-movflags','+faststart',str(target)],stdout=log,stderr=log)
            deadline = time.monotonic()+300
            while encoder.poll() is None:
                check_cancelled()
                if time.monotonic()>deadline:
                    raise RuntimeError('Individual export encoding timed out.')
                time.sleep(.1)
        if encoder.returncode or not target.is_file() or not target.stat().st_size:
            raise RuntimeError('Individual video encoding failed.')
        raw.unlink()
        manifest = {'subject':job['subject'],'track_ids':sorted(ids),'source_video':result['video_path'],
            'source_result':result['result_id'],'output_video':str(target),'output_dir':str(output),
            'start_seconds':result['start_seconds'],'fps':result['fps'],'frames':n,'visible_frames':visible,
            'duration_seconds':n/result['fps'],'masked':bool(job.get('masked')),
            'note':'Human-assigned track IDs; black frames retain timestamps when the subject is not detected. No audio. Masked crops use a black background, not transparency.'}
        (output/'manifest.json').write_text(json.dumps(manifest,indent=2))
        emit('result',result=manifest)
    finally:
        cap.release(); writer.release()
        if encoder and encoder.poll() is None:
            encoder.terminate()
            try: encoder.wait(timeout=2)
            except subprocess.TimeoutExpired:
                encoder.kill();encoder.wait()
