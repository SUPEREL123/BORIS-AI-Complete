#!/usr/bin/env python3
"""
Standalone VLM Server (Port 5002)
Uses Qwen 3.8 Flash via OpenRouter to describe video frames.

Completely separate from the segmentation server (port 5001).
Users upload a video, then frames are sampled (1 per 20 by default)
and sent to Qwen 3.8 Flash for description.
"""

import os
import sys
import time
import uuid
import json
import base64
import threading
from pathlib import Path

from flask import Flask, request, jsonify, render_template_string
from dotenv import load_dotenv
import cv2
import numpy as np
from openai import OpenAI

# Load env
load_dotenv(Path(__file__).resolve().parent / ".env")

# Config
PORT = 5002
BORIS_AI_AGENT_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BORIS_AI_AGENT_DIR / "vlm_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# OpenRouter client
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    print("⚠️  WARNING: OPENROUTER_API_KEY not set in .env file!")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY or "missing"
)

# Flask app
app = Flask(__name__)

# Status store
status_store = {}
status_lock = threading.Lock()

# HTML template
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🤖 Qwen VLM Video Description</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh; padding: 20px;
        }
        .container {
            max-width: 900px; margin: 0 auto;
            background: white; border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            padding: 40px;
        }
        h1 {
            text-align: center; color: #333;
            margin-bottom: 10px; font-size: 2em;
        }
        .subtitle {
            text-align: center; color: #666;
            margin-bottom: 30px; font-size: 1em;
        }
        .model-badge {
            display: inline-block;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; padding: 4px 12px;
            border-radius: 12px; font-size: 0.85em;
            margin-left: 8px; vertical-align: middle;
        }
        .form-group { margin-bottom: 20px; }
        label {
            display: block; margin-bottom: 8px;
            color: #555; font-weight: 600;
        }
        input[type="file"], input[type="text"], input[type="number"] {
            width: 100%; padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 8px; font-size: 1em;
        }
        input[type="number"] { width: 200px; }
        button {
            display: block; width: 100%;
            padding: 14px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; border: none;
            border-radius: 10px; font-size: 1.05em;
            font-weight: 600; cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        button:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
        }
        button:disabled { background: #ccc; cursor: not-allowed; }
        .status {
            margin-top: 20px; padding: 15px;
            border-radius: 10px; display: none;
        }
        .status.show { display: block; }
        .status.info { background: #d1ecf1; color: #0c5460; }
        .status.success { background: #d4edda; color: #155724; }
        .status.error { background: #f8d7da; color: #721c24; }
        .progress-container { margin-top: 20px; display: none; }
        .progress-container.show { display: block; }
        .progress-bar {
            width: 100%; height: 24px;
            background: #e0e0e0; border-radius: 12px; overflow: hidden;
        }
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            width: 0%; transition: width 0.3s;
            display: flex; align-items: center;
            justify-content: center; color: white;
            font-weight: 600; font-size: 0.9em;
        }
        .progress-text {
            text-align: center; margin-top: 10px;
            color: #555; font-size: 0.95em;
        }
        .current-desc {
            margin-top: 15px; padding: 12px;
            background: #f8f9fa;
            border-left: 4px solid #667eea;
            border-radius: 4px;
            font-style: italic; color: #555;
            display: none;
        }
        .results { margin-top: 30px; }
        .stats-row {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
            gap: 12px; margin-bottom: 25px;
        }
        .stat-card {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            padding: 16px; border-radius: 10px;
            text-align: center;
        }
        .stat-value {
            font-size: 1.8em; font-weight: 700; color: #667eea;
        }
        .stat-label {
            font-size: 0.85em; color: #666; margin-top: 4px;
        }
        .description-card {
            background: white; padding: 18px;
            border-radius: 10px; margin-bottom: 12px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            border-left: 4px solid #667eea;
        }
        .description-card.error {
            border-left-color: #d32f2f; opacity: 0.7;
        }
        .desc-time {
            font-weight: 700; color: #667eea;
            font-family: 'Courier New', monospace;
            margin-bottom: 8px; font-size: 0.95em;
        }
        .desc-text {
            color: #2c3e50; line-height: 1.5;
            font-size: 0.95em; margin-bottom: 8px;
        }
        .desc-meta {
            font-size: 0.8em; color: #999;
            display: flex; gap: 12px;
        }
        .empty {
            text-align: center; padding: 30px;
            color: #999; font-style: italic;
        }
        .file-info {
            margin-top: 10px; padding: 10px;
            background: #e8f5e9; border-radius: 8px;
            color: #2e7d32; display: none;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 AI Video Description<span class="model-badge">Qwen 3.8 Flash</span></h1>
        <p class="subtitle">Upload a video and get AI descriptions of what's happening in each frame</p>

        <div class="form-group">
            <label for="videoFile">📤 Upload your video:</label>
            <input type="file" id="videoFile" accept="video/*">
            <div id="fileInfo" class="file-info"></div>
        </div>

        <div class="form-group">
            <label for="frameInterval">🎞️ Describe every N frames (default 20):</label>
            <input type="number" id="frameInterval" min="1" max="500" value="20">
        </div>

        <div class="form-group">
            <label for="context">📝 Optional context (what is the video about?):</label>
            <input type="text" id="context" placeholder="e.g., a panda eating bamboo, lions in the wild...">
        </div>

        <button id="startBtn" onclick="startDescription()">
            🪄 Generate Descriptions
        </button>

        <div id="status" class="status"></div>

        <div id="progressContainer" class="progress-container">
            <div class="progress-bar">
                <div id="progressFill" class="progress-fill">0%</div>
            </div>
            <div class="progress-text" id="progressText">Initializing...</div>
            <div class="current-desc" id="currentDesc"></div>
        </div>

        <div id="results" class="results"></div>
    </div>

    <script>
        let pollInterval = null;
        let sessionId = null;

        // Show file info when selected
        document.getElementById('videoFile').addEventListener('change', function(e) {
            const file = e.target.files[0];
            const info = document.getElementById('fileInfo');
            if (file) {
                const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
                info.textContent = `✓ Selected: ${file.name} (${sizeMB} MB)`;
                info.style.display = 'block';
            } else {
                info.style.display = 'none';
            }
        });

        function showStatus(message, type) {
            const div = document.getElementById('status');
            div.innerHTML = message;
            div.className = 'status show ' + type;
        }

        async function startDescription() {
            const fileInput = document.getElementById('videoFile');
            const frameInterval = parseInt(document.getElementById('frameInterval').value) || 20;
            const context = document.getElementById('context').value.trim();

            if (!fileInput.files[0]) {
                showStatus('⚠️ Please select a video file first', 'error');
                return;
            }

            const btn = document.getElementById('startBtn');
            btn.disabled = true;
            btn.textContent = '⏳ Uploading & processing...';

            document.getElementById('progressContainer').classList.add('show');
            document.getElementById('results').innerHTML = '<div class="empty">🤖 AI is analyzing frames...</div>';
            showStatus('📤 Uploading video...', 'info');

            try {
                const formData = new FormData();
                formData.append('video', fileInput.files[0]);
                formData.append('frame_interval', frameInterval);
                formData.append('context', context);

                const response = await fetch('/api/upload_and_describe', {
                    method: 'POST',
                    body: formData
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.error || 'Upload failed');
                }

                sessionId = data.session_id;
                showStatus(`✅ Started! Will describe ~${data.estimated_descriptions} frames using Qwen 3.8 Flash`, 'info');

                // Start polling
                pollInterval = setInterval(() => pollStatus(), 1500);

            } catch (error) {
                showStatus('❌ Error: ' + error.message, 'error');
                btn.disabled = false;
                btn.textContent = '🪄 Generate Descriptions';
                document.getElementById('progressContainer').classList.remove('show');
            }
        }

        async function pollStatus() {
            if (!sessionId) return;

            try {
                const controller = new AbortController();
                const timeoutId = setTimeout(() => controller.abort(), 5000);

                const response = await fetch('/api/status/' + sessionId, {
                    signal: controller.signal
                });
                clearTimeout(timeoutId);

                const data = await response.json();

                if (data.status === 'not_found') {
                    clearInterval(pollInterval);
                    return;
                }

                const progress = data.progress || 0;
                document.getElementById('progressFill').style.width = progress + '%';
                document.getElementById('progressFill').textContent = progress + '%';
                document.getElementById('progressText').textContent =
                    `Frame ${data.frames_processed || 0}/${data.total_frames || 0} • ${data.descriptions_count || 0} descriptions generated`;

                if (data.current_description) {
                    const cur = document.getElementById('currentDesc');
                    cur.style.display = 'block';
                    cur.innerHTML = '<strong>Latest:</strong> "' + data.current_description + '"';
                }

                if (data.status === 'completed') {
                    clearInterval(pollInterval);
                    showStatus(`✅ Completed! ${data.descriptions_count} descriptions generated`, 'success');
                    document.getElementById('startBtn').disabled = false;
                    document.getElementById('startBtn').textContent = '🪄 Generate Descriptions';
                    document.getElementById('currentDesc').style.display = 'none';
                    loadResults(data.descriptions_file);
                } else if (data.status === 'error') {
                    clearInterval(pollInterval);
                    showStatus('❌ Error: ' + (data.error || 'Unknown'), 'error');
                    document.getElementById('startBtn').disabled = false;
                    document.getElementById('startBtn').textContent = '🪄 Generate Descriptions';
                }
            } catch (error) {
                console.error('Poll error:', error);
            }
        }

        async function loadResults(filename) {
            try {
                const response = await fetch('/api/results/' + filename);
                const data = await response.json();

                if (!data.descriptions || data.descriptions.length === 0) {
                    document.getElementById('results').innerHTML = '<div class="empty">No descriptions generated</div>';
                    return;
                }

                const stats = data.stats || {};
                const successful = data.descriptions.filter(d => d.success).length;

                let html = '<div class="stats-row">';
                html += `<div class="stat-card"><div class="stat-value">${data.descriptions.length}</div><div class="stat-label">Total</div></div>`;
                html += `<div class="stat-card"><div class="stat-value">${successful}</div><div class="stat-label">Successful</div></div>`;
                html += `<div class="stat-card"><div class="stat-value">${stats.total_tokens || 0}</div><div class="stat-label">Tokens</div></div>`;
                html += `<div class="stat-card"><div class="stat-value">${data.frame_interval}</div><div class="stat-label">Frame Interval</div></div>`;
                html += '</div>';

                data.descriptions.forEach(desc => {
                    const cls = desc.success ? '' : 'error';
                    html += `<div class="description-card ${cls}">`;
                    html += `<div class="desc-time">⏱️ ${desc.time_str || '00:00.000'} <span style="color:#999;font-weight:400;">(Frame ${desc.frame})</span></div>`;
                    html += `<div class="desc-text">${escapeHtml(desc.description || '(no description)')}</div>`;
                    html += `<div class="desc-meta"><span>🤖 ${desc.model || 'unknown'}</span><span>📊 ${desc.tokens || 0} tokens</span></div>`;
                    html += '</div>';
                });

                document.getElementById('results').innerHTML = html;
            } catch (error) {
                console.error('Load results error:', error);
            }
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
    </script>
</body>
</html>
"""


def describe_frame_with_qwen(frame_b64: str, context: str, frame_number: int) -> dict:
    """Send a frame to Qwen 3.8 Flash and get description."""
    prompt = (
        f"Analyze this video frame and describe what is happening in 1-2 concise sentences. "
        f"Focus on actions, movements, and notable details. Be specific and observational."
    )
    if context:
        prompt += f"\n\nContext: The video is about: {context}"

    try:
        response = client.chat.completions.create(
            model="qwen/qwen3.8-flash",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{frame_b64}"
                            },
                        },
                    ],
                }
            ],
            max_tokens=150,
            temperature=0.7,
            timeout=60,
        )
        content = response.choices[0].message.content
        description = (content or "").strip()
        tokens = response.usage.total_tokens if response.usage else 0

        return {
            "description": description,
            "success": bool(description),
            "tokens": tokens,
            "model": "qwen/qwen3.8-flash",
            "error": None,
        }
    except Exception as e:
        return {
            "description": f"[Error: {str(e)[:200]}]",
            "success": False,
            "tokens": 0,
            "model": "qwen/qwen3.8-flash",
            "error": str(e),
        }


def process_video(session_id: str, video_path: Path, frame_interval: int, context: str):
    """Process video in background thread."""
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            with status_lock:
                status_store[session_id]["status"] = "error"
                status_store[session_id]["error"] = "Failed to open video"
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        with status_lock:
            status_store[session_id]["total_frames"] = total_frames
            status_store[session_id]["fps"] = fps
            status_store[session_id]["status"] = "processing"

        print(f"🤖 Processing {video_path.name} ({total_frames} frames, every {frame_interval})")

        descriptions = []
        frame_count = 0
        sampled_count = 0
        total_tokens = 0
        successful = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            # Sample every Nth frame
            if frame_count % frame_interval == 0:
                time_sec = frame_count / fps if fps > 0 else 0
                minutes = int(time_sec // 60)
                seconds = time_sec % 60
                time_str = f"{minutes:02d}:{seconds:06.3f}"

                # Resize for speed
                h, w = frame.shape[:2]
                max_dim = 768
                if max(h, w) > max_dim:
                    scale = max_dim / max(h, w)
                    new_w, new_h = int(w * scale), int(h * scale)
                    frame_resized = cv2.resize(frame, (new_w, new_h))
                else:
                    frame_resized = frame

                # Encode to JPEG
                _, buffer = cv2.imencode(".jpg", frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 75])
                frame_b64 = base64.b64encode(buffer.tobytes()).decode()

                print(f"🤖 Frame {frame_count}/{total_frames} at {time_str}...")
                result = describe_frame_with_qwen(frame_b64, context, frame_count)

                descriptions.append({
                    "frame": frame_count,
                    "time_sec": round(time_sec, 3),
                    "time_str": time_str,
                    "description": result["description"],
                    "success": result["success"],
                    "tokens": result["tokens"],
                    "model": result["model"],
                })

                sampled_count += 1
                total_tokens += result["tokens"]
                if result["success"]:
                    successful += 1

                progress = int((frame_count / total_frames) * 100)
                with status_lock:
                    status_store[session_id].update({
                        "progress": progress,
                        "frames_processed": frame_count,
                        "descriptions_count": sampled_count,
                        "current_description": result["description"][:120],
                    })

        cap.release()

        # Save descriptions JSON
        descriptions_filename = f"descriptions_{session_id}.json"
        descriptions_path = UPLOAD_DIR / descriptions_filename

        with open(descriptions_path, "w") as f:
            json.dump({
                "video_name": video_path.name,
                "frame_interval": frame_interval,
                "context": context,
                "total_frames": total_frames,
                "sampled_frames": sampled_count,
                "descriptions": descriptions,
                "stats": {
                    "total_tokens": total_tokens,
                    "successful": successful,
                    "failed": sampled_count - successful,
                    "model": "qwen/qwen3.8-flash",
                },
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, f, indent=2)

        with status_lock:
            status_store[session_id].update({
                "status": "completed",
                "progress": 100,
                "descriptions_file": descriptions_filename,
                "descriptions_count": sampled_count,
                "current_description": "",
            })

        print(f"✅ Done! {sampled_count} descriptions, {total_tokens} tokens")

    except Exception as e:
        import traceback
        traceback.print_exc()
        with status_lock:
            status_store[session_id]["status"] = "error"
            status_store[session_id]["error"] = str(e)


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/upload_and_describe", methods=["POST"])
def upload_and_describe():
    """Upload video and start description."""
    if "video" not in request.files:
        return jsonify({"error": "No video file"}), 400

    video_file = request.files["video"]
    if not video_file.filename:
        return jsonify({"error": "Empty filename"}), 400

    frame_interval = int(request.form.get("frame_interval", 20))
    context = request.form.get("context", "")

    # Save video
    unique_id = uuid.uuid4().hex[:8]
    original_ext = Path(video_file.filename).suffix or ".mp4"
    saved_filename = f"upload_{unique_id}{original_ext}"
    video_path = UPLOAD_DIR / saved_filename
    video_file.save(str(video_path))
    print(f"📤 Saved: {video_path}")

    session_id = unique_id

    # Init status
    with status_lock:
        status_store[session_id] = {
            "status": "starting",
            "progress": 0,
            "frames_processed": 0,
            "total_frames": 0,
            "descriptions_count": 0,
            "current_description": "",
        }

    # Estimate
    try:
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        estimated = total_frames // frame_interval
    except Exception:
        estimated = 0

    # Start background thread
    thread = threading.Thread(
        target=process_video,
        args=(session_id, video_path, frame_interval, context),
        daemon=True,
    )
    thread.start()

    return jsonify({
        "success": True,
        "session_id": session_id,
        "estimated_descriptions": estimated,
        "message": f"Will describe ~{estimated} frames using Qwen 3.8 Flash",
    })


@app.route("/api/status/<session_id>")
def get_status(session_id):
    with status_lock:
        if session_id in status_store:
            return jsonify(status_store[session_id])
        return jsonify({"status": "not_found"}), 404


@app.route("/api/results/<filename>")
def get_results(filename):
    path = UPLOAD_DIR / filename
    if not path.exists():
        return jsonify({"error": "Not found"}), 404
    with open(path, "r") as f:
        return jsonify(json.load(f))


def run():
    print("=" * 60)
    print("🤖 Qwen 3.8 Flash VLM Server")
    print("=" * 60)
    print(f"Server: http://localhost:{PORT}")
    print(f"Uploads: {UPLOAD_DIR}")
    print(f"API Key: {'✓ loaded' if OPENROUTER_API_KEY else '✗ MISSING'}")
    print(f"Model: qwen/qwen3.8-flash")
    print("=" * 60)
    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)


if __name__ == "__main__":
    run()
