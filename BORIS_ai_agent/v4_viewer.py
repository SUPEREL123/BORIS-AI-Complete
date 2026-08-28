#!/usr/bin/env python3
"""
V4 Results Viewer (Port 5003)
Simple web UI to display V4.py results (annotated frames + descriptions).
"""

from flask import Flask, jsonify, render_template_string, send_from_directory, request
from pathlib import Path
import json

app = Flask(__name__)
BORIS_AI_AGENT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BORIS_AI_AGENT_DIR / "v4_results"
PORT = 5003


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>V4 Results Viewer</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: #f5f5f5;
            padding: 20px;
        }
        h1 {
            color: #333;
            margin-bottom: 20px;
            text-align: center;
        }
        .video-list {
            max-width: 1200px;
            margin: 0 auto;
        }
        .video-card {
            background: white;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 30px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        .video-header {
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
            margin-bottom: 15px;
        }
        .video-name {
            font-size: 1.4em;
            font-weight: 700;
            color: #333;
        }
        .video-stats {
            display: flex;
            gap: 20px;
            margin-top: 8px;
            font-size: 0.9em;
            color: #666;
        }
        .stat {
            background: #f0f0f0;
            padding: 4px 10px;
            border-radius: 4px;
        }
        .frames-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 15px;
        }
        .frame-card {
            background: #fafafa;
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid #e0e0e0;
        }
        .frame-card img {
            width: 100%;
            height: 200px;
            object-fit: cover;
            background: #000;
        }
        .frame-info {
            padding: 12px;
        }
        .frame-time {
            font-family: 'Courier New', monospace;
            font-weight: 700;
            color: #667eea;
            font-size: 0.95em;
        }
        .frame-animal {
            margin-top: 6px;
            color: #555;
            font-size: 0.85em;
        }
        .frame-action {
            margin-top: 6px;
            background: #e8f5e9;
            color: #2e7d32;
            padding: 6px 10px;
            border-radius: 4px;
            font-weight: 600;
            font-size: 0.9em;
            display: inline-block;
        }
        .frame-action.error {
            background: #fee;
            color: #c62828;
        }
        .frame-tokens {
            margin-top: 8px;
            display: flex;
            gap: 8px;
            font-size: 0.75em;
            color: #666;
        }
        .frame-tokens .token-in {
            color: #1976d2;
            font-weight: 600;
        }
        .frame-tokens .token-out {
            color: #f57c00;
            font-weight: 600;
        }
        .frame-tokens .token-total {
            color: #555;
            font-weight: 700;
            margin-left: auto;
        }
        .frame-price {
            margin-top: 4px;
            display: flex;
            gap: 8px;
            font-size: 0.7em;
            color: #666;
            font-family: 'Courier New', monospace;
        }
        .frame-price .price-in {
            color: #0d47a1;
        }
        .frame-price .price-out {
            color: #e65100;
        }
        .frame-price .price-total {
            color: #1b5e20;
            font-weight: 700;
            margin-left: auto;
        }
        .token-stats {
            margin-top: 8px;
        }
        .token-stats .token-in {
            background: #e3f2fd;
            color: #1565c0;
        }
        .token-stats .token-out {
            background: #fff3e0;
            color: #e65100;
        }
        .token-stats .token-total {
            background: #f3e5f5;
            color: #6a1b9a;
        }
        .price-stats {
            margin-top: 8px;
        }
        .price-stats .price-in {
            background: #e8f5e9;
            color: #1b5e20;
        }
        .price-stats .price-out {
            background: #fff8e1;
            color: #f57f17;
        }
        .price-stats .price-total {
            background: #ffebee;
            color: #b71c1c;
            font-weight: 700;
        }
        .empty {
            text-align: center;
            padding: 40px;
            color: #999;
        }

        /* Upload section */
        .upload-section {
            max-width: 1200px;
            margin: 0 auto 30px;
            background: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        .upload-section h2 {
            margin-bottom: 15px;
            color: #333;
            font-size: 1.2em;
        }
        .upload-form {
            display: grid;
            grid-template-columns: 2fr 2fr 1fr auto;
            gap: 10px;
            align-items: center;
        }
        .upload-form input {
            padding: 10px;
            border: 2px solid #e0e0e0;
            border-radius: 6px;
            font-size: 0.95em;
        }
        .upload-form input[type="file"] {
            padding: 8px;
        }
        .upload-form button {
            padding: 10px 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 6px;
            font-weight: 600;
            cursor: pointer;
            font-size: 0.95em;
            white-space: nowrap;
        }
        .upload-form button:hover:not(:disabled) {
            transform: translateY(-1px);
            box-shadow: 0 4px 10px rgba(102, 126, 234, 0.3);
        }
        .upload-form button:disabled {
            background: #ccc;
            cursor: not-allowed;
        }
        .upload-status {
            margin-top: 12px;
            padding: 10px;
            border-radius: 6px;
            font-size: 0.9em;
            display: none;
        }
        .upload-status.show { display: block; }
        .upload-status.info { background: #d1ecf1; color: #0c5460; }
        .upload-status.success { background: #d4edda; color: #155724; }
        .upload-status.error { background: #f8d7da; color: #721c24; }
        .upload-progress {
            margin-top: 8px;
            height: 6px;
            background: #e0e0e0;
            border-radius: 3px;
            overflow: hidden;
        }
        .upload-progress-bar {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            width: 0%;
            transition: width 0.3s;
        }
    </style>
</head>
<body>
    <h1>🎬 V4 Results Viewer</h1>

    <div class="upload-section">
        <h2>📤 Upload & Process New Video</h2>
        <div class="upload-form">
            <input type="file" id="videoFile" accept="video/*">
            <input type="text" id="contextInput" placeholder="Context (optional, e.g. 'elephant drinking water')">
            <input type="number" id="fpsInput" min="0.1" max="10" step="0.1" value="1.0" placeholder="FPS">
            <button id="uploadBtn" onclick="uploadVideo()">🚀 Upload & Process</button>
        </div>
        <div id="uploadStatus" class="upload-status"></div>
    </div>

    <div class="video-list" id="videoList">
        <div class="empty">Loading...</div>
    </div>

    <script>
        async function loadResults() {
            try {
                const response = await fetch('/api/results');
                const data = await response.json();

                const container = document.getElementById('videoList');

                if (!data.videos || data.videos.length === 0) {
                    container.innerHTML = '<div class="empty">No V4 results yet. Run V4.py first!</div>';
                    return;
                }

                container.innerHTML = '';

                for (const video of data.videos) {
                    const card = document.createElement('div');
                    card.className = 'video-card';

                    const successful = video.frames_described_successfully || 0;
                    const detected = video.frames_with_animal || 0;
                    const total = video.frames_sampled || 0;

                    let html = `
                        <div class="video-header">
                            <div class="video-name">${video.video_name}</div>
                            <div class="video-stats">
                                <span class="stat">${total} frames @ ${video.target_fps} fps</span>
                                <span class="stat">🐾 ${detected} detected</span>
                                <span class="stat">🤖 ${successful} described</span>
                                <span class="stat">⏱️ ${video.elapsed_seconds}s</span>
                            </div>
                            <div class="video-stats token-stats">
                                <span class="stat token-in">📥 Input: ${video.total_input_tokens || 0} tokens</span>
                                <span class="stat token-out">📤 Output: ${video.total_output_tokens || 0} tokens</span>
                                <span class="stat token-total">📊 Total: ${video.total_tokens || 0} tokens</span>
                            </div>
                            <div class="video-stats price-stats">
                                <span class="stat price-in">💵 Input: $${(video.total_price && video.total_price.input_cost || 0).toFixed(4)}</span>
                                <span class="stat price-out">💵 Output: $${(video.total_price && video.total_price.output_cost || 0).toFixed(4)}</span>
                                <span class="stat price-total">💰 Total: $${(video.total_price && video.total_price.total_cost || 0).toFixed(4)}</span>
                            </div>
                        </div>
                        <div class="frames-grid">
                    `;

                    for (const frame of video.results) {
                        const imgName = frame.annotated_frame.split('/').pop();
                        const action = frame.vlm.description || 'no description';
                        const isError = !frame.vlm.success;
                        const animal = frame.yoloe.animal_detected ? 'animal detected' : 'no animal';

                        html += `
                            <div class="frame-card">
                                <img src="/frame/${imgName}" alt="frame ${frame.frame_index}">
                                <div class="frame-info">
                                    <div class="frame-time">⏱️ ${frame.time_str} • Frame ${frame.frame_index}</div>
                                    <div class="frame-animal">🐾 ${animal} (conf: ${frame.yoloe.confidence.toFixed(2)})</div>
                                    <div class="frame-action ${isError ? 'error' : ''}">${action}</div>
                                    <div class="frame-tokens">
                                        <span class="token-in">📥 ${frame.vlm.input_tokens || 0}</span>
                                        <span class="token-out">📤 ${frame.vlm.output_tokens || 0}</span>
                                        <span class="token-total">Σ ${frame.vlm.tokens || 0}</span>
                                    </div>
                                    <div class="frame-price">
                                        <span class="price-in">$${(frame.vlm.price && frame.vlm.price.input_cost || 0).toFixed(5)}</span>
                                        <span class="price-out">$${(frame.vlm.price && frame.vlm.price.output_cost || 0).toFixed(5)}</span>
                                        <span class="price-total">$${(frame.vlm.price && frame.vlm.price.total_cost || 0).toFixed(5)}</span>
                                    </div>
                                </div>
                            </div>
                        `;
                    }

                    html += '</div>';
                    card.innerHTML = html;
                    container.appendChild(card);
                }
            } catch (error) {
                console.error('Error:', error);
                document.getElementById('videoList').innerHTML = '<div class="empty">Error loading results</div>';
            }
        }

        // Upload & process video
        async function uploadVideo() {
            const fileInput = document.getElementById('videoFile');
            const contextInput = document.getElementById('contextInput');
            const fpsInput = document.getElementById('fpsInput');
            const btn = document.getElementById('uploadBtn');
            const status = document.getElementById('uploadStatus');

            if (!fileInput.files[0]) {
                status.className = 'upload-status show error';
                status.textContent = '⚠️ Please select a video file';
                return;
            }

            btn.disabled = true;
            btn.textContent = '⏳ Processing...';
            status.className = 'upload-status show info';
            status.innerHTML = `📤 Uploading ${fileInput.files[0].name}...<div class="upload-progress"><div class="upload-progress-bar" id="uploadBar"></div></div>`;

            try {
                const formData = new FormData();
                formData.append('video', fileInput.files[0]);
                formData.append('context', contextInput.value);
                formData.append('fps', fpsInput.value);

                // Simulate upload progress
                let prog = 0;
                const bar = document.getElementById('uploadBar');
                const progInterval = setInterval(() => {
                    prog = Math.min(prog + 10, 90);
                    if (bar) bar.style.width = prog + '%';
                }, 200);

                const response = await fetch('/api/process', {
                    method: 'POST',
                    body: formData
                });

                clearInterval(progInterval);
                if (bar) bar.style.width = '100%';

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.error || 'Processing failed');
                }

                status.className = 'upload-status show success';
                status.innerHTML = `✅ Done! Processed ${data.frames_sampled} frames in ${data.elapsed_seconds}s. <a href="#" onclick="loadResults(); return false;">Refresh to view results</a>`;

                // Reload results
                setTimeout(() => loadResults(), 1000);

            } catch (error) {
                status.className = 'upload-status show error';
                status.innerHTML = `❌ Error: ${error.message}`;
            } finally {
                btn.disabled = false;
                btn.textContent = '🚀 Upload & Process';
                // Reset file input
                fileInput.value = '';
            }
        }

        loadResults();
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/results")
def get_results():
    """List all V4 results."""
    videos = []

    for json_file in sorted(RESULTS_DIR.glob("*_v4_result.json")):
        try:
            with open(json_file, "r") as f:
                data = json.load(f)
            videos.append(data)
        except Exception as e:
            print(f"Error reading {json_file}: {e}")

    return jsonify({"videos": videos})


@app.route("/frame/<filename>")
def serve_frame(filename):
    """Serve annotated frame images."""
    return send_from_directory(str(RESULTS_DIR), filename)


@app.route("/api/process", methods=["POST"])
def process_video():
    """Upload video and run V4 pipeline on it."""
    if "video" not in request.files:
        return jsonify({"error": "No video file uploaded"}), 400

    video_file = request.files["video"]
    if not video_file.filename:
        return jsonify({"error": "Empty filename"}), 400

    context = request.form.get("context", "")
    try:
        fps = float(request.form.get("fps", 1.0))
    except ValueError:
        fps = 1.0

    # Save uploaded video
    import uuid
    unique_id = uuid.uuid4().hex[:8]
    original_ext = Path(video_file.filename).suffix or ".mp4"
    saved_filename = f"upload_{unique_id}{original_ext}"
    saved_path = BORIS_AI_AGENT_DIR / saved_filename
    video_file.save(str(saved_path))
    print(f"📤 Saved uploaded video: {saved_path}")

    # Run V4 pipeline
    try:
        import V4
        analyzer = V4.V4FullVideoAnalyzer()
        result = analyzer.analyze_video(saved_path, context=context, target_fps=fps)

        if "error" in result:
            return jsonify({"error": result["error"]}), 500

        return jsonify({
            "success": True,
            "video_name": result.get("video_name"),
            "frames_sampled": result.get("frames_sampled"),
            "elapsed_seconds": result.get("elapsed_seconds"),
            "frames_described_successfully": result.get("frames_described_successfully"),
            "total_tokens": result.get("total_tokens"),
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("=" * 50)
    print(f"🎬 V4 Results Viewer: http://localhost:{PORT}")
    print(f"   Results dir: {RESULTS_DIR}")
    print("=" * 50)
    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)
