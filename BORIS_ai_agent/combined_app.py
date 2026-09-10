#!/usr/bin/env python3
"""
Combined Animal Detection App (Port 5004)

Workflow:
1. User uploads video + enters animal name + selects frame
2. Backend runs YOLOE segmentation on selected frame
3. After segmentation completes, "Detect Animal with AI" button appears
4. User clicks button → VLM (Mistral) describes the animal
5. Shows description + price

Features:
- Single-page UI with progressive disclosure
- Real-time progress updates
- Price calculation for VLM calls
- Clean, modern interface
"""

import os
import sys
import json
import time
import uuid
import base64
import threading
import subprocess
from pathlib import Path
from typing import Optional, Dict

from flask import Flask, request, jsonify, render_template_string, send_from_directory
from dotenv import load_dotenv
import cv2
import numpy as np
from openai import OpenAI
from ultralytics import YOLOE

# Load env
load_dotenv(Path(__file__).resolve().parent / ".env")

# Config
BORIS_AI_AGENT_DIR = Path(__file__).resolve().parent
MODEL_PATH = BORIS_AI_AGENT_DIR / "yoloe-26l-seg.pt"
UPLOAD_DIR = BORIS_AI_AGENT_DIR / "combined_uploads"
RESULTS_DIR = BORIS_AI_AGENT_DIR / "combined_results"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
VLM_MODEL = "mistralai/mistral-small-3.2-24b-instruct"
PORT = 5004

# Pricing (USD per 1M tokens)
PRICE_INPUT_PER_M = 0.35
PRICE_OUTPUT_PER_M = 2.75

# Flask app
app = Flask(__name__)

# Status store
status_store = {}
status_lock = threading.Lock()


def calculate_price(input_tokens: int, output_tokens: int) -> dict:
    """Calculate cost in USD."""
    input_cost = (input_tokens / 1_000_000) * PRICE_INPUT_PER_M
    output_cost = (output_tokens / 1_000_000) * PRICE_OUTPUT_PER_M
    return {
        "input_cost": round(input_cost, 6),
        "output_cost": round(output_cost, 6),
        "total_cost": round(input_cost + output_cost, 6),
    }


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🐾 Combined Animal Detection</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh; padding: 20px;
        }
        .container {
            max-width: 1000px; margin: 0 auto;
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
        .step {
            background: #f8f9fa;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 20px;
            border-left: 4px solid #667eea;
        }
        .step.disabled {
            opacity: 0.5;
            pointer-events: none;
        }
        .step.completed {
            border-left-color: #28a745;
            background: #f0fff4;
        }
        .step-header {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 15px;
        }
        .step-number {
            background: #667eea;
            color: white;
            width: 30px; height: 30px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
        }
        .step.completed .step-number {
            background: #28a745;
        }
        .step-title {
            font-size: 1.2em;
            font-weight: 700;
            color: #333;
        }
        .form-group { margin-bottom: 15px; }
        label {
            display: block; margin-bottom: 6px;
            color: #555; font-weight: 600;
            font-size: 0.95em;
        }
        input[type="file"], input[type="text"], input[type="number"] {
            width: 100%; padding: 10px;
            border: 2px solid #e0e0e0;
            border-radius: 6px;
            font-size: 0.95em;
        }
        button {
            padding: 12px 24px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; border: none;
            border-radius: 8px; font-size: 1em;
            font-weight: 600; cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        button:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        button:disabled {
            background: #ccc; cursor: not-allowed;
        }
        .btn-success {
            background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
        }
        .btn-success:hover:not(:disabled) {
            box-shadow: 0 5px 15px rgba(40, 167, 69, 0.4);
        }
        .status {
            margin-top: 10px; padding: 10px;
            border-radius: 6px; font-size: 0.9em;
            display: none;
        }
        .status.show { display: block; }
        .status.info { background: #d1ecf1; color: #0c5460; }
        .status.success { background: #d4edda; color: #155724; }
        .status.error { background: #f8d7da; color: #721c24; }
        .progress-bar {
            width: 100%; height: 8px;
            background: #e0e0e0; border-radius: 4px;
            overflow: hidden; margin-top: 8px;
        }
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            width: 0%; transition: width 0.3s;
        }
        .result-section {
            margin-top: 20px;
            padding: 15px;
            background: white;
            border-radius: 8px;
            border: 1px solid #e0e0e0;
        }
        .result-image {
            width: 100%;
            max-height: 400px;
            object-fit: contain;
            background: #000;
            border-radius: 6px;
        }
        .result-info {
            margin-top: 10px;
            padding: 10px;
            background: #f8f9fa;
            border-radius: 6px;
            font-size: 0.9em;
        }
        .result-info p { margin-bottom: 5px; }
        .vlm-result {
            margin-top: 15px;
            padding: 15px;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            border-radius: 8px;
        }
        .vlm-description {
            font-size: 1.1em;
            color: #2c3e50;
            margin-bottom: 10px;
            font-weight: 600;
        }
        .vlm-price {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            font-size: 0.85em;
        }
        .price-badge {
            padding: 4px 10px;
            border-radius: 4px;
            font-family: 'Courier New', monospace;
        }
        .price-input { background: #e8f5e9; color: #1b5e20; }
        .price-output { background: #fff8e1; color: #f57f17; }
        .price-total { background: #ffebee; color: #b71c1c; font-weight: 700; }
        .frame-info {
            display: flex;
            gap: 15px;
            margin-top: 10px;
            font-size: 0.9em;
            color: #666;
        }
        .frame-info span {
            background: #e0e0e0;
            padding: 4px 10px;
            border-radius: 4px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🐾 Combined Animal Detection</h1>
        <p class="subtitle">Upload video → Segment → Detect with AI</p>

        <!-- Step 1: Upload -->
        <div class="step" id="step1">
            <div class="step-header">
                <div class="step-number">1</div>
                <div class="step-title">📤 Upload Video & Configure</div>
            </div>
            <div class="form-group">
                <label for="videoFile">Video file:</label>
                <input type="file" id="videoFile" accept="video/*">
            </div>
            <div class="form-group">
                <label for="animalName">Animal name (e.g., lion, panda, elephant):</label>
                <input type="text" id="animalName" placeholder="e.g., lion">
            </div>
            <div class="form-group">
                <label for="frameNumber">Frame number to analyze (0 = first frame):</label>
                <input type="number" id="frameNumber" min="0" value="0">
            </div>
            <button id="uploadBtn" onclick="uploadAndSegment()">🚀 Upload & Segment</button>
            <div id="uploadStatus" class="status"></div>
        </div>

        <!-- Step 2: Segmentation Result -->
        <div class="step disabled" id="step2">
            <div class="step-header">
                <div class="step-number">2</div>
                <div class="step-title">🎯 Segmentation Result</div>
            </div>
            <div id="segmentationResult"></div>
        </div>

        <!-- Step 3: VLM Detection -->
        <div class="step disabled" id="step3">
            <div class="step-header">
                <div class="step-number">3</div>
                <div class="step-title">🤖 AI Animal Detection</div>
            </div>
            <div id="vlmSection">
                <p style="color: #666; margin-bottom: 15px;">
                    Click below to send the segmented frame to <strong>Mistral Small 3.2 24B</strong> via OpenRouter for AI description.
                </p>
                <div style="background: #fff3cd; padding: 10px; border-radius: 6px; margin-bottom: 15px; font-size: 0.85em;">
                    💰 <strong>Estimated cost:</strong> ~$0.0001 per frame
                    (Input: $0.35/1M tokens, Output: $2.75/1M tokens)
                </div>
                <button id="vlmBtn" class="btn-success" onclick="detectWithVLM()">🤖 Detect Animal with AI</button>
                <div id="vlmStatus" class="status"></div>
                <div id="vlmResult"></div>
            </div>
        </div>
    </div>

    <script>
        let sessionId = null;
        let segmentationData = null;

        function showStatus(elementId, message, type) {
            const el = document.getElementById(elementId);
            el.innerHTML = message;
            el.className = 'status show ' + type;
        }

        async function uploadAndSegment() {
            const fileInput = document.getElementById('videoFile');
            const animalInput = document.getElementById('animalName');
            const frameInput = document.getElementById('frameNumber');
            const btn = document.getElementById('uploadBtn');

            if (!fileInput.files[0]) {
                showStatus('uploadStatus', '⚠️ Please select a video file', 'error');
                return;
            }
            if (!animalInput.value.trim()) {
                showStatus('uploadStatus', '⚠️ Please enter an animal name', 'error');
                return;
            }

            btn.disabled = true;
            btn.textContent = '⏳ Processing...';
            showStatus('uploadStatus', '📤 Uploading & segmenting...<div class="progress-bar"><div class="progress-fill" id="uploadBar"></div></div>', 'info');

            try {
                const formData = new FormData();
                formData.append('video', fileInput.files[0]);
                formData.append('animal', animalInput.value.trim());
                formData.append('frame_number', frameInput.value);

                // Simulate progress
                let prog = 0;
                const bar = document.getElementById('uploadBar');
                const progInterval = setInterval(() => {
                    prog = Math.min(prog + 15, 90);
                    if (bar) bar.style.width = prog + '%';
                }, 300);

                const response = await fetch('/api/segment', {
                    method: 'POST',
                    body: formData
                });

                clearInterval(progInterval);
                if (bar) bar.style.width = '100%';

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.error || 'Segmentation failed');
                }

                sessionId = data.session_id;
                segmentationData = data;

                showStatus('uploadStatus', '✅ Segmentation complete!', 'success');

                // Show segmentation result
                showSegmentationResult(data);

                // Enable step 3
                document.getElementById('step3').classList.remove('disabled');
                document.getElementById('step2').classList.add('completed');

            } catch (error) {
                showStatus('uploadStatus', '❌ Error: ' + error.message, 'error');
            } finally {
                btn.disabled = false;
                btn.textContent = '🚀 Upload & Segment';
            }
        }

        function showSegmentationResult(data) {
            const html = `
                <div class="result-section">
                    <img class="result-image" src="/frame/${data.annotated_filename}" alt="segmented frame">
                    <div class="result-info">
                        <p><strong>🎯 Animal:</strong> ${data.animal}</p>
                        <p><strong>📊 Confidence:</strong> ${(data.confidence * 100).toFixed(1)}%</p>
                        <p><strong>📐 Bounding Box:</strong> [${data.bbox.join(', ')}]</p>
                        <p><strong>🎬 Frame:</strong> ${data.frame_number} at ${data.time_str}</p>
                    </div>
                </div>
            `;
            document.getElementById('segmentationResult').innerHTML = html;
        }

        async function detectWithVLM() {
            if (!sessionId) {
                showStatus('vlmStatus', '⚠️ Please complete segmentation first', 'error');
                return;
            }

            const btn = document.getElementById('vlmBtn');
            btn.disabled = true;
            btn.textContent = '⏳ Analyzing...';
            showStatus('vlmStatus', '🤖 Sending frame to Mistral VLM...', 'info');

            try {
                const response = await fetch('/api/vlm_detect', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ session_id: sessionId })
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.error || 'VLM detection failed');
                }

                showVLMResult(data);
                showStatus('vlmStatus', '✅ AI detection complete!', 'success');

            } catch (error) {
                showStatus('vlmStatus', '❌ Error: ' + error.message, 'error');
            } finally {
                btn.disabled = false;
                btn.textContent = '🤖 Detect Animal with AI';
            }
        }

        function showVLMResult(data) {
            const html = `
                <div class="vlm-result">
                    <div class="vlm-description">🤖 ${data.description}</div>
                    <div class="vlm-price">
                        <span class="price-badge price-input">📥 Input: ${data.input_tokens} tokens ($${data.price.input_cost.toFixed(5)})</span>
                        <span class="price-badge price-output">📤 Output: ${data.output_tokens} tokens ($${data.price.output_cost.toFixed(5)})</span>
                        <span class="price-badge price-total">💰 Total: $${data.price.total_cost.toFixed(5)}</span>
                    </div>
                    <div class="frame-info">
                        <span>🤖 Model: ${data.model.split('/').pop()}</span>
                        <span>⏱️ ${data.elapsed_seconds}s</span>
                    </div>
                </div>
            `;
            document.getElementById('vlmResult').innerHTML = html;
        }
    </script>
</body>
</html>
"""


def run_yoloe_segmentation(video_path: Path, animal_name: str, frame_number: int) -> Dict:
    """Run YOLOE segmentation on a specific frame."""
    print(f"🎯 Running YOLOE on {video_path.name}, frame {frame_number}, animal: {animal_name}")

    # Load model
    model = YOLOE(str(MODEL_PATH))
    model.set_classes([animal_name])

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Could not open video: {video_path}"}

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Seek to specific frame
    if frame_number >= total_frames:
        cap.release()
        return {"error": f"Frame {frame_number} exceeds total frames ({total_frames})"}

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return {"error": f"Could not read frame {frame_number}"}

    # Run YOLOE
    results = model.predict(frame, conf=0.15, verbose=False)

    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return {"error": f"No {animal_name} detected in frame {frame_number}"}

    # Get best detection
    boxes = results[0].boxes
    best_idx = 0
    best_conf = 0
    for i, box in enumerate(boxes):
        conf = float(box.conf[0])
        if conf > best_conf:
            best_conf = conf
            best_idx = i

    box = boxes[best_idx]
    xyxy = box.xyxy[0].cpu().numpy()
    x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])

    # Get annotated frame
    annotated = results[0].plot()

    # Save annotated frame
    session_id = uuid.uuid4().hex[:8]
    annotated_filename = f"segmented_{session_id}.jpg"
    annotated_path = RESULTS_DIR / annotated_filename
    cv2.imwrite(str(annotated_path), annotated)

    # Calculate time
    time_sec = frame_number / fps if fps > 0 else 0
    minutes = int(time_sec // 60)
    seconds = time_sec % 60
    time_str = f"{minutes:02d}:{seconds:05.2f}"

    print(f"✅ Detected {animal_name} with confidence {best_conf:.3f}")

    return {
        "session_id": session_id,
        "animal": animal_name,
        "confidence": best_conf,
        "bbox": [x1, y1, x2, y2],
        "frame_number": frame_number,
        "time_str": time_str,
        "annotated_filename": annotated_filename,
        "annotated_path": str(annotated_path),
        "video_path": str(video_path),
    }


def run_vlm_detection(annotated_path: Path, animal_name: str) -> Dict:
    """Send annotated frame to VLM for description."""
    print(f"🤖 Running VLM detection on {annotated_path.name}")

    if not OPENROUTER_API_KEY:
        return {"error": "OPENROUTER_API_KEY not set"}

    # Load and resize image
    img = cv2.imread(str(annotated_path))
    h, w = img.shape[:2]
    max_dim = 512
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    # Encode
    _, buffer = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    img_b64 = base64.b64encode(buffer.tobytes()).decode()

    # Prompt
    prompt = (
        f"What animal and what action? "
        f"Answer in this format: [animal] [action]. "
        f"Use simple words. No adjectives. Example: '{animal_name} walking'"
    )

    # Call VLM
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)

    start_time = time.time()
    try:
        response = client.chat.completions.create(
            model=VLM_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                ]
            }],
            max_tokens=80,
            temperature=0.7,
            timeout=60,
        )

        content = response.choices[0].message.content
        description = (content or "").strip()

        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0
        total_tokens = response.usage.total_tokens if response.usage else 0

        price = calculate_price(input_tokens, output_tokens)
        elapsed = round(time.time() - start_time, 2)

        print(f"✅ VLM: {description} (in:{input_tokens} out:{output_tokens} ${price['total_cost']:.5f})")

        return {
            "description": description,
            "model": VLM_MODEL,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "price": price,
            "elapsed_seconds": elapsed,
            "success": bool(description),
        }

    except Exception as e:
        return {"error": str(e)}


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/segment", methods=["POST"])
def segment():
    """Upload video and run YOLOE segmentation."""
    if "video" not in request.files:
        return jsonify({"error": "No video file"}), 400

    video_file = request.files["video"]
    if not video_file.filename:
        return jsonify({"error": "Empty filename"}), 400

    animal = request.form.get("animal", "animal").strip()
    try:
        frame_number = int(request.form.get("frame_number", 0))
    except ValueError:
        frame_number = 0

    # Save video
    unique_id = uuid.uuid4().hex[:8]
    original_ext = Path(video_file.filename).suffix or ".mp4"
    saved_filename = f"upload_{unique_id}{original_ext}"
    saved_path = UPLOAD_DIR / saved_filename
    video_file.save(str(saved_path))

    # Run segmentation
    result = run_yoloe_segmentation(saved_path, animal, frame_number)

    if "error" in result:
        return jsonify(result), 400

    return jsonify(result)


@app.route("/api/vlm_detect", methods=["POST"])
def vlm_detect():
    """Run VLM detection on previously segmented frame."""
    data = request.get_json()
    session_id = data.get("session_id")

    if not session_id:
        return jsonify({"error": "No session_id provided"}), 400

    # Find the annotated frame
    annotated_path = RESULTS_DIR / f"segmented_{session_id}.jpg"
    if not annotated_path.exists():
        return jsonify({"error": "Segmentation result not found. Please segment first."}), 404

    # Get animal name from filename or pass it
    # For simplicity, use generic "animal"
    result = run_vlm_detection(annotated_path, "animal")

    if "error" in result:
        return jsonify(result), 500

    return jsonify(result)


@app.route("/frame/" + chr(60) + "filename" + chr(62))
def serve_frame(filename):
    """Serve annotated frame images."""
    return send_from_directory(str(RESULTS_DIR), filename)


if __name__ == "__main__":
    print("=" * 60)
    print("🐾 Combined Animal Detection App")
    print("=" * 60)
    print(f"Server: http://localhost:{PORT}")
    print(f"Model: {MODEL_PATH.name}")
    print(f"VLM: {VLM_MODEL}")
    print(f"Pricing: ${PRICE_INPUT_PER_M}/1M input, ${PRICE_OUTPUT_PER_M}/1M output")
    print("=" * 60)
    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)
