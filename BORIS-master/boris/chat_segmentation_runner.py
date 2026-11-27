"""Isolated YOLOE inference entry point. No Qt or chatbot credentials enter here."""
import csv
import json
import math
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

CANCELLED = False


def cancel(*_):
    global CANCELLED
    CANCELLED = True


def check_cancelled():
    if CANCELLED:
        raise RuntimeError('Segmentation cancelled. Partial output was not published.')


def emit(kind, **data):
    print('BORIS_JOB ' + json.dumps({'kind': kind, **data}), flush=True)


def validate_job(job):
    prompts = job.get('prompts')
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= 20 or any(not isinstance(x, str) or not x.strip() or len(x) > 100 for x in prompts):
        raise ValueError('Provide between 1 and 20 nonempty object prompts (up to 100 characters each).')
    for key, default, low, high in [('confidence', .25, .01, .95), ('start_seconds', 0, 0, 1e7), ('max_seconds', 0, 0, 1e7), ('output_fps', 15, 1, 60)]:
        value = job.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'Invalid {key}: expected a finite number between {low} and {high}.')
    if not isinstance(job.get('track', True), bool):
        raise ValueError('track must be true or false')
    path = Path(job['video_path']).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}:
        raise ValueError('Select an existing local video file.')
    return path


def run_job(job):
    video = validate_job(job)
    output = Path(job['output_dir']).resolve()
    output.mkdir(parents=True, exist_ok=False)  # Never reuse an earlier run's files.
    emit('progress', percent=0, message='Loading YOLOE and text encoder…')
    import cv2
    import torch
    from ultralytics import YOLOE

    model = YOLOE(job.get('model_path', 'yoloe-26s-seg.pt'))
    model.set_classes([p.strip() for p in job['prompts']])
    check_cancelled()
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    cap = cv2.VideoCapture(str(video))
    writer = None
    encoder = None
    started = time.perf_counter()
    try:
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(source_fps) or source_fps <= 0 or total <= 0:
            raise ValueError('Video could not be decoded or has no valid frame rate/duration.')
        first = round(job.get('start_seconds', 0) * source_fps)
        if first >= total:
            raise ValueError('Start time is past the end of the video.')
        end = total
        if job.get('max_seconds', 0):
            end = min(total, first + max(1, round(job['max_seconds'] * source_fps)))
        fps = min(source_fps, job.get('output_fps', 15))
        sample_count = math.ceil((end - first) * fps / source_fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        frame_index = first
        frames = 0
        labels = Counter()
        seen_tracks = set()
        track_counts = Counter()
        rows = []
        raw = output / 'annotated-partial.mp4'
        poster = output / 'preview.jpg'
        target_index = first
        width = height = 0
        with (output / 'masks.jsonl').open('w') as masks:
            while frame_index < end:
                check_cancelled()
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f'Video decoding stopped at frame {frame_index}; output is incomplete.')
                if frame_index < target_index:
                    frame_index += 1
                    continue
                # Bound output size, preserving aspect ratio and even dimensions for H.264.
                scale = min(1, 960 / frame.shape[1])
                width = max(2, int(frame.shape[1] * scale) // 2 * 2)
                height = max(2, int(frame.shape[0] * scale) // 2 * 2)
                frame = cv2.resize(frame, (width, height))
                if writer is None:
                    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError('Could not create the annotated video.')
                kwargs = dict(device=device, conf=job.get('confidence', .25), imgsz=640, retina_masks=True, verbose=False)
                if job.get('track', True):
                    result = model.track(frame, persist=True, tracker='bytetrack.yaml', **kwargs)[0]
                else:
                    result = model.predict(frame, **kwargs)[0]
                annotated = result.plot(color_mode='instance', line_width=2)
                timestamp = frame_index / source_fps
                cv2.putText(annotated, f'YOLOE | source {timestamp:.2f}s | human review required', (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1, cv2.LINE_AA)
                writer.write(annotated)
                if frames == 0:
                    cv2.imwrite(str(poster), annotated)
                instances = []
                for i, box in enumerate(result.boxes):
                    label = result.names[int(box.cls.item())]
                    tid = int(box.id.item()) if box.id is not None else None
                    conf = float(box.conf.item())
                    labels[label] += 1
                    if tid is not None:
                        seen_tracks.add(tid)
                        track_counts[tid] += 1
                    xyxy = box.xyxy[0].tolist()
                    rows.append([frames, frame_index, timestamp, label, tid, conf, *xyxy])
                    instances.append({'label': label, 'track_id': tid, 'confidence': conf,
                                      'polygon': result.masks.xy[i].tolist() if result.masks is not None else []})
                masks.write(json.dumps({'output_frame': frames, 'source_frame': frame_index, 'source_time': timestamp, 'instances': instances}) + '\n')
                frames += 1
                target_index = first + round(frames * source_fps / fps)
                if frames % 5 == 0 or frames == sample_count:
                    emit('progress', percent=min(90, round(frames / sample_count * 90)), message=f'Segmenting frame {frames}/{sample_count}')
                frame_index += 1
        if not frames:
            raise RuntimeError('No frames were processed.')
        writer.release()
        writer = None
        check_cancelled()
        emit('progress', percent=95, message='Preparing playable MP4…')
        target = output / 'annotated.mp4'
        with (output / 'encoding.log').open('w') as log:
            encoder = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-i', str(raw), '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', str(target)], stdout=log, stderr=log)
            deadline = time.monotonic() + 300
            while encoder.poll() is None:
                check_cancelled()
                if time.monotonic() > deadline:
                    raise RuntimeError('Video encoding timed out.')
                time.sleep(.1)
        if encoder.returncode or not target.is_file() or target.stat().st_size == 0:
            raise RuntimeError('MP4 encoding failed; check encoding.log in the results folder.')
        raw.unlink()
        with (output / 'detections.csv').open('w', newline='') as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(['output_frame','source_frame','source_seconds','prompt','track_id','confidence','x1','y1','x2','y2'])
            csv_writer.writerows(rows)
        summary = dict(video_path=str(video), output_video=str(target), preview=str(poster), output_dir=str(output),
                       prompts=job['prompts'], confidence=job.get('confidence', .25), tracking=job.get('track', True),
                       model=job.get('model_path', 'yoloe-26s-seg.pt'), device=device, frames=frames, fps=fps,
                       start_seconds=first/source_fps, duration_seconds=frames/fps, source_duration_seconds=total/source_fps, source_fps=source_fps,
                       detections_by_prompt=dict(labels), track_count=len(seen_tracks), track_frame_counts=dict(track_counts),
                       output_width=width, output_height=height, elapsed_seconds=time.perf_counter()-started,
                       warning='Masks and IDs require human review. Track counts are not a count of individual animals. IDs may fragment or switch. Output has no audio.')
        (output / 'summary.json').write_text(json.dumps(summary, indent=2))
        emit('result', result=summary)
        return summary
    finally:
        cap.release()
        if writer:
            writer.release()
        if encoder and encoder.poll() is None:
            encoder.terminate()
            try:
                encoder.wait(timeout=2)
            except subprocess.TimeoutExpired:
                encoder.kill()
                encoder.wait()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, cancel)
    try:
        job = json.loads(sys.stdin.readline())
        if job.get('operation') == 'extract':
            from animal_extract import extract_individual
            extract_individual(job, emit, check_cancelled)
        elif job.get('operation') == 'action_crops':
            from animal_actions import prepare_action_crops
            prepare_action_crops(job, emit, check_cancelled)
        else:
            run_job(job)
    except Exception as exc:
        emit('error', message=str(exc))
        sys.exit(1)
