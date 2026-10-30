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
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max upload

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
            max-width: 1000px; min-width: 360px; margin: 0 auto;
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
        .result-video {
            width: 100%;
            min-width: 320px;
            max-height: 500px;
            background: #000;
            border-radius: 6px;
            display: block;
        }
        .descriptions-list {
            max-height: 600px;
            overflow-y: auto;
            margin: 15px 0;
            padding: 12px;
            background: #f8f9fa;
            border-radius: 8px;
        }
        .description-item {
            display: flex;
            align-items: center;
            gap: 16px;
            padding: 12px;
            margin-bottom: 12px;
            background: white;
            border-left: 4px solid #667eea;
            border-radius: 8px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.08);
            transition: transform 0.15s, box-shadow 0.15s;
        }
        .description-item:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.12);
        }
        .description-frame {
            width: 160px;
            height: 100px;
            object-fit: cover;
            border-radius: 6px;
            background: #000;
            flex-shrink: 0;
            cursor: zoom-in;
            transition: transform 0.2s;
        }
        .description-frame:hover {
            transform: scale(1.05);
        }
        .description-text {
            display: flex;
            flex-direction: column;
            gap: 6px;
            flex: 1;
        }
        .description-text strong {
            color: #1a1a2e;
            font-size: 1.15em;
            font-weight: 600;
        }
        .description-time {
            color: #667eea;
            font-size: 0.9em;
            font-weight: 500;
        }
        .description-item p {
            margin: 5px 0 0 0;
            color: #555;
        }
        /* Lightbox / modal for magnified image */
        .image-modal {
            display: none;
            position: fixed;
            z-index: 9999;
            left: 0; top: 0;
            width: 100%; height: 100%;
            background: rgba(0,0,0,0.9);
            justify-content: center;
            align-items: center;
            flex-direction: column;
            cursor: zoom-out;
        }
        .image-modal.active {
            display: flex;
        }
        .image-modal img {
            max-width: 90%;
            max-height: 80%;
            border-radius: 8px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.5);
        }
        .image-modal .modal-caption {
            color: white;
            margin-top: 16px;
            font-size: 1.1em;
            text-align: center;
        }
        .image-modal .modal-close {
            position: absolute;
            top: 20px; right: 30px;
            color: white;
            font-size: 2em;
            cursor: pointer;
            background: none;
            border: none;
            line-height: 1;
        }
        .modal-arrow {
            position: absolute;
            top: 50%;
            transform: translateY(-50%);
            background: rgba(0,0,0,0.5);
            color: white;
            border: none;
            font-size: 2.5em;
            padding: 10px 18px;
            cursor: pointer;
            border-radius: 8px;
            line-height: 1;
            transition: background 0.2s;
            user-select: none;
            z-index: 10;
        }
        .modal-arrow:hover {
            background: rgba(102, 126, 234, 0.8);
        }
        .modal-prev { left: 20px; }
        .modal-next { right: 20px; }
        .modal-counter {
            color: white;
            margin-top: 12px;
            font-size: 1em;
            background: rgba(0,0,0,0.5);
            padding: 6px 16px;
            border-radius: 20px;
        }
        .vlm-summary {
            padding: 10px;
            background: #e3f2fd;
            border-radius: 6px;
            margin-bottom: 10px;
            font-size: 0.9em;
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
    <!-- Image modal / lightbox -->
    <div class="image-modal" id="imageModal" onclick="closeImageModal()">
        <button class="modal-close" onclick="closeImageModal()">&times;</button>
        <button class="modal-arrow modal-prev" id="modalPrev" onclick="navigateModal(-1, event)">&#10094;</button>
        <button class="modal-arrow modal-next" id="modalNext" onclick="navigateModal(1, event)">&#10095;</button>
        <img id="modalImg" src="" alt="magnified frame" onclick="event.stopPropagation()">
        <div class="modal-caption" id="modalCaption" onclick="event.stopPropagation()"></div>
        <div class="modal-counter" id="modalCounter" onclick="event.stopPropagation()"></div>
    </div>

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
            <button id="uploadBtn" onclick="uploadAndSegment()">🚀 Upload & Segment Full Video</button>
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
                <div class="step-title">🤖 Action Detection</div>
            </div>
            <div id="vlmSection">
                <p style="color: #666; margin-bottom: 15px;">
                    Click below to send sampled frames from the segmented video to <strong>Mistral Small 3.2 24B</strong> via OpenRouter for AI description.
                </p>
                <div class="form-group">
                    <label for="frameInterval">Describe every N seconds (e.g., 2 = detect at 1st, 3rd, 5th... second, 1 frame per second):</label>
                    <input type="number" id="frameInterval" min="1" value="2" step="1">
                </div>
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
        let currentDescriptions = [];
        let currentModalIndex = 0;

        function showStatus(elementId, message, type) {
            const el = document.getElementById(elementId);
            el.innerHTML = message;
            el.className = 'status show ' + type;
        }

        async function uploadAndSegment() {
            const fileInput = document.getElementById('videoFile');
            const animalInput = document.getElementById('animalName');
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
            showStatus('uploadStatus', '📤 Uploading & segmenting full video...<div class="progress-bar"><div class="progress-fill" id="uploadBar"></div></div>', 'info');

            try {
                const formData = new FormData();
                formData.append('video', fileInput.files[0]);
                formData.append('animal', animalInput.value.trim());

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

                // Enable step 2 and step 3
                document.getElementById('step2').classList.remove('disabled');
                document.getElementById('step2').classList.add('completed');
                document.getElementById('step3').classList.remove('disabled');

                // Scroll to video
                setTimeout(() => {
                    const video = document.querySelector('video');
                    if (video) video.scrollIntoView({behavior: 'smooth', block: 'center'});
                }, 100);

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
                    <video class="result-video" controls playsinline preload="auto" style="width:100%;max-width:640px;">
                        <source src="/video/${data.video_filename}" type="video/mp4">
                        Your browser does not support the video tag.
                    </video>
                    <div class="result-info">
                        <p><strong>🎯 Animal:</strong> ${data.animal}</p>
                        <p><strong>📊 Detection Rate:</strong> ${data.detected_frames}/${data.total_frames} frames (${((data.detected_frames/data.total_frames)*100).toFixed(1)}%)</p>
                        <p><strong>📈 Avg Confidence:</strong> ${(data.avg_confidence * 100).toFixed(1)}%</p>
                        <p><strong>🎬 Video:</strong> ${data.width}x${data.height} @ ${data.fps} fps, ${data.duration}s</p>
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

            const secondsInterval = parseInt(document.getElementById('frameInterval').value) || 2;
            const btn = document.getElementById('vlmBtn');
            btn.disabled = true;
            btn.textContent = '⏳ Analyzing...';
            showStatus('vlmStatus', `🤖 Sending frames to Mistral VLM (every ${secondsInterval}s, 1 frame per second)...`, 'info');

            try {
                const response = await fetch('/api/vlm_detect', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        session_id: sessionId,
                        seconds_interval: secondsInterval,
                        animal: document.getElementById('animalName').value || 'animal'
                    })
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.error || 'VLM detection failed');
                }

                showVLMResult(data);
                showStatus('vlmStatus', `✅ AI detection complete! Analyzed ${data.sampled_frames} frames.`, 'success');

            } catch (error) {
                showStatus('vlmStatus', '❌ Error: ' + error.message, 'error');
            } finally {
                btn.disabled = false;
                btn.textContent = '🤖 Detect Animal with AI';
            }
        }

        function showVLMResult(data) {
            currentDescriptions = data.descriptions || [];
            let descriptionsHtml = '';
            if (currentDescriptions.length > 0) {
                descriptionsHtml = '<div class="descriptions-list">' +
                    currentDescriptions.map((d, i) =>
                        `<div class="description-item">
                            <img class="description-frame" src="/frame/${d.frame_filename}" alt="frame at ${d.time_str}" onclick="openImageModal(${i})">
                            <div class="description-text">
                                <strong>${d.description}</strong>
                                <span class="description-time">⏱️ Second ${d.second} (${d.time_str})</span>
                            </div>
                        </div>`
                    ).join('') + '</div>';
            }

            const html = `
                <div class="vlm-result">
                    <div class="vlm-summary">
                        <strong>📊 Summary:</strong> Analyzed ${data.sampled_frames} of ${data.total_frames} frames
                        (every ${data.seconds_interval}s, 1 frame per second) in ${data.elapsed_seconds}s
                    </div>
                    ${descriptionsHtml}
                    <div class="vlm-price">
                        <span class="price-badge price-input">📥 Input: ${data.total_input_tokens} tokens ($${data.total_price.input_cost.toFixed(5)})</span>
                        <span class="price-badge price-output">📤 Output: ${data.total_output_tokens} tokens ($${data.total_price.output_cost.toFixed(5)})</span>
                        <span class="price-badge price-total">💰 Total: $${data.total_price.total_cost.toFixed(5)}</span>
                    </div>
                    <div class="frame-info">
                        <span>🤖 Model: ${data.model.split('/').pop()}</span>
                    </div>
                </div>
            `;
            document.getElementById('vlmResult').innerHTML = html;
        }
        function openImageModal(index) {
            currentModalIndex = index;
            updateModalContent();
            document.getElementById('imageModal').classList.add('active');
        }

        function updateModalContent() {
            const d = currentDescriptions[currentModalIndex];
            if (!d) return;
            document.getElementById('modalImg').src = '/frame/' + d.frame_filename;
            document.getElementById('modalCaption').innerHTML =
                `<strong>${d.description}</strong><br><span style="color:#aaa;">⏱️ Second ${d.second} (${d.time_str})</span>`;
            document.getElementById('modalCounter').textContent =
                `${currentModalIndex + 1} / ${currentDescriptions.length}`;

            // Hide prev arrow on first, next on last
            document.getElementById('modalPrev').style.display =
                currentModalIndex === 0 ? 'none' : 'block';
            document.getElementById('modalNext').style.display =
                currentModalIndex === currentDescriptions.length - 1 ? 'none' : 'block';
        }

        function navigateModal(direction, event) {
            if (event) event.stopPropagation();
            const newIndex = currentModalIndex + direction;
            if (newIndex < 0 || newIndex >= currentDescriptions.length) return;
            currentModalIndex = newIndex;
            updateModalContent();
        }

        function closeImageModal() {
            document.getElementById('imageModal').classList.remove('active');
        }

        // Close modal on Escape, navigate with arrow keys
        document.addEventListener('keydown', (e) => {
            const modal = document.getElementById('imageModal');
            if (!modal.classList.contains('active')) return;
            if (e.key === 'Escape') closeImageModal();
            else if (e.key === 'ArrowLeft') navigateModal(-1, e);
            else if (e.key === 'ArrowRight') navigateModal(1, e);
        });
    </script>
</body>
</html>
"""


def run_yoloe_segmentation(video_path: Path, animal_name: str) -> Dict:
    """Run YOLOE segmentation on the entire video."""
    print(f"🎯 Running YOLOE on full video: {video_path.name}, animal: {animal_name}")

    # Load model
    model = YOLOE(str(MODEL_PATH))
    model.set_classes([animal_name])

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Could not open video: {video_path}"}

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Downsample to 20 fps if original is higher (speeds up processing)
    TARGET_FPS = 20.0
    if original_fps > TARGET_FPS:
        frame_step = max(1, int(round(original_fps / TARGET_FPS)))
        fps = TARGET_FPS
        print(f"📹 Video: {width}x{height}, {original_fps:.2f} fps → downsampled to {fps:.2f} fps (every {frame_step} frames)")
    else:
        frame_step = 1
        fps = original_fps
        print(f"📹 Video: {width}x{height}, {fps:.2f} fps, {total_frames} frames")

    # Create output video writer
    session_id = uuid.uuid4().hex[:8]
    output_filename = f"segmented_{session_id}.mp4"
    output_path = RESULTS_DIR / output_filename

    # Try avc1 first, fall back to mp4v
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not out.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    # Process each frame (skipping frames if downsampling)
    frame_count = 0
    processed_count = 0
    detected_count = 0
    confidences = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Skip frames if downsampling
        if frame_step > 1 and (frame_count - 1) % frame_step != 0:
            continue

        processed_count += 1

        # Run YOLOE on this frame
        results = model.predict(frame, conf=0.15, verbose=False)

        # Get annotated frame
        if results and len(results) > 0:
            annotated = results[0].plot()
            if results[0].boxes is not None and len(results[0].boxes) > 0:
                detected_count += 1
                best_conf = float(results[0].boxes.conf.max())
                confidences.append(best_conf)
        else:
            annotated = frame

        out.write(annotated)

    cap.release()
    out.release()

    # Calculate stats
    avg_conf = sum(confidences) / len(confidences) if confidences else 0
    duration = total_frames / original_fps if original_fps > 0 else 0

    print(f"✅ Segmentation complete: {detected_count}/{processed_count} frames detected (of {total_frames} total), avg conf: {avg_conf:.3f}")

    return {
        "session_id": session_id,
        "animal": animal_name,
        "video_filename": output_filename,
        "total_frames": total_frames,
        "processed_frames": processed_count,
        "detected_frames": detected_count,
        "avg_confidence": round(avg_conf, 3),
        "fps": round(fps, 2),
        "original_fps": round(original_fps, 2),
        "duration": round(duration, 2),
        "width": width,
        "height": height,
    }


def run_vlm_detection(video_path: Path, animal_name: str, seconds_interval: int = 2) -> Dict:
    """Send sampled frames from video to VLM for description.

    Samples 1 frame per second at every Nth second.
    e.g. seconds_interval=2 → frames at 1st, 3rd, 5th... second.
    """
    print(f"🤖 Running VLM detection on {video_path.name} (every {seconds_interval}s, 1 frame per second)")

    if not OPENROUTER_API_KEY:
        return {"error": "OPENROUTER_API_KEY not set"}

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Could not open video: {video_path}"}

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    # Build target timestamps: 1st, 3rd, 5th... second (if interval=2)
    # i.e. second 1, 1+2, 1+2+2, ... up to duration
    target_seconds = []
    t = 1  # start at 1st second
    while t <= duration:
        target_seconds.append(t)
        t += seconds_interval

    print(f"📹 Video: {fps:.2f} fps, {total_frames} frames, {duration:.1f}s duration")
    print(f"📍 Will sample {len(target_seconds)} frames at seconds: {target_seconds}")

    # Sample frames at each target second (1 frame per second)
    descriptions = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost = 0.0
    sampled_count = 0

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)

    start_time = time.time()

    for target_sec in target_seconds:
        # Seek to the frame at this second
        frame_number = int(target_sec * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        if not ret:
            print(f"⚠️ Could not read frame at {target_sec}s (frame {frame_number}), skipping")
            continue

        minutes = int(target_sec // 60)
        seconds = target_sec % 60
        time_str = f"{minutes:02d}:{seconds:05.2f}"

        # Resize for speed
        h, w = frame.shape[:2]
        max_dim = 512
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            frame_resized = cv2.resize(frame, (int(w * scale), int(h * scale)))
        else:
            frame_resized = frame

        # Encode
        _, buffer = cv2.imencode(".jpg", frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 75])
        img_b64 = base64.b64encode(buffer.tobytes()).decode()

        # Prompt
        prompt = (
            f"What animal and what action? "
            f"Answer in this format: [animal] [action]. "
            f"Use simple words. No adjectives. Example: '{animal_name} walking'"
        )

        # Save the frame image to disk so the UI can display it
        frame_filename = f"vlm_frame_{video_path.stem.replace('segmented_', '')}_{int(target_sec)}s.jpg"
        frame_save_path = RESULTS_DIR / frame_filename
        cv2.imwrite(str(frame_save_path), frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 85])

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
            price = calculate_price(input_tokens, output_tokens)

            total_input_tokens += input_tokens
            total_output_tokens += output_tokens
            total_cost += price["total_cost"]

            descriptions.append({
                "frame": frame_number,
                "time_str": time_str,
                "second": target_sec,
                "description": description,
                "frame_filename": frame_filename,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "price": price,
            })

            sampled_count += 1
            print(f"🤖 {time_str} (frame {frame_number}): {description} (${price['total_cost']:.5f})")

            # 1-second pause between API calls to avoid rate limiting
            if target_sec < target_seconds[-1]:
                time.sleep(1)

        except Exception as e:
            print(f"❌ {time_str} (frame {frame_number}) failed: {e}")
            descriptions.append({
                "frame": frame_number,
                "time_str": time_str,
                "second": target_sec,
                "frame_filename": frame_filename,
                "description": f"[Error: {str(e)[:100]}]",
                "input_tokens": 0,
                "output_tokens": 0,
                "price": {"input_cost": 0, "output_cost": 0, "total_cost": 0},
            })

    cap.release()

    elapsed = round(time.time() - start_time, 2)

    return {
        "descriptions": descriptions,
        "total_frames": total_frames,
        "sampled_frames": sampled_count,
        "seconds_interval": seconds_interval,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "total_price": {
            "input_cost": round((total_input_tokens / 1_000_000) * PRICE_INPUT_PER_M, 6),
            "output_cost": round((total_output_tokens / 1_000_000) * PRICE_OUTPUT_PER_M, 6),
            "total_cost": round(total_cost, 6),
        },
        "elapsed_seconds": elapsed,
        "model": VLM_MODEL,
        "success": True,
    }


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/segment", methods=["POST"])
def segment():
    """Upload video and run YOLOE segmentation on entire video."""
    if "video" not in request.files:
        return jsonify({"error": "No video file"}), 400

    video_file = request.files["video"]
    if not video_file.filename:
        return jsonify({"error": "Empty filename"}), 400

    animal = request.form.get("animal", "animal").strip()

    # Save video
    unique_id = uuid.uuid4().hex[:8]
    original_ext = Path(video_file.filename).suffix or ".mp4"
    saved_filename = f"upload_{unique_id}{original_ext}"
    saved_path = UPLOAD_DIR / saved_filename
    video_file.save(str(saved_path))

    # Run segmentation on full video
    result = run_yoloe_segmentation(saved_path, animal)

    if "error" in result:
        return jsonify(result), 400

    return jsonify(result)


@app.route("/api/vlm_detect", methods=["POST"])
def vlm_detect():
    """Run VLM detection on segmented video with seconds interval."""
    data = request.get_json()
    session_id = data.get("session_id")
    seconds_interval = int(data.get("seconds_interval", 2))
    animal_name = data.get("animal", "animal")

    if not session_id:
        return jsonify({"error": "No session_id provided"}), 400

    # Find the segmented video
    video_path = RESULTS_DIR / f"segmented_{session_id}.mp4"
    if not video_path.exists():
        return jsonify({"error": "Segmentation result not found. Please segment first."}), 404

    # Run VLM on sampled frames (1 frame per second at every Nth second)
    result = run_vlm_detection(video_path, animal_name, seconds_interval)

    if "error" in result:
        return jsonify(result), 500

    return jsonify(result)


@app.route("/frame/" + chr(60) + "filename" + chr(62))
def serve_frame(filename):
    """Serve annotated frame images."""
    return send_from_directory(str(RESULTS_DIR), filename)


@app.route("/video/" + chr(60) + "filename" + chr(62))
def serve_video(filename):
    """Serve segmented video files."""
    return send_from_directory(str(RESULTS_DIR), filename)


@app.route("/pages/" + chr(60) + "filename" + chr(62))
def serve_page(filename):
    """Serve standalone HTML pages from BORIS_ai_agent."""
    return send_from_directory(str(BORIS_AI_AGENT_DIR), filename)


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
