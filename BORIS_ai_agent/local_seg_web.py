"""
Local YOLOE Segmentation Web Platform
Upload video, input animal name, and run YOLOE segmentation locally
Stream video directly without saving to disk
"""

from flask import Flask, request, jsonify, render_template_string, Response
from pathlib import Path
import sys
import os
import uuid
import cv2
import numpy as np
import threading
import time
import json
import io

# Add the BORIS_ai_agent directory to the path
BORIS_AI_AGENT_DIR = Path(__file__).resolve().parent
if str(BORIS_AI_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(BORIS_AI_AGENT_DIR))

from ultralytics import YOLOE

# ==================== CONFIGURATION ====================
MODEL_PATH = BORIS_AI_AGENT_DIR / "yoloe-26l-seg.pt"
OUTPUT_DIR = BORIS_AI_AGENT_DIR / "local_seg"
# ======================================================

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Initialize Flask app
app = Flask(__name__)

# Progress tracking store
progress_store = {}
progress_lock = threading.Lock()

# HTML template for the web interface
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>YOLOE Local Segmentation</title>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 800px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            padding: 40px;
        }
        
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 30px;
            font-size: 2.5em;
        }
        
        .form-group {
            margin-bottom: 25px;
        }
        
        label {
            display: block;
            margin-bottom: 10px;
            color: #555;
            font-weight: 600;
            font-size: 1.1em;
        }
        
        input[type="text"],
        input[type="file"] {
            width: 100%;
            padding: 15px;
            border: 2px solid #e0e0e0;
            border-radius: 10px;
            font-size: 1em;
            transition: border-color 0.3s;
        }
        
        input[type="text"]:focus,
        input[type="file"]:focus {
            outline: none;
            border-color: #667eea;
        }
        
        button {
            width: 100%;
            padding: 18px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 1.2em;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
        }
        
        button:active {
            transform: translateY(0);
        }
        
        button:disabled {
            background: #ccc;
            cursor: not-allowed;
            transform: none;
        }
        
        .status {
            margin-top: 20px;
            padding: 20px;
            border-radius: 10px;
            background: #f8f9fa;
            display: none;
        }
        
        .status.show {
            display: block;
        }
        
        .status.success {
            background: #d4edda;
            border: 1px solid #c3e6cb;
            color: #155724;
        }
        
        .status.error {
            background: #f8d7da;
            border: 1px solid #f5c6cb;
            color: #721c24;
        }
        
        .status.info {
            background: #d1ecf1;
            border: 1px solid #bee5eb;
            color: #0c5460;
        }
        
        .video-container {
            margin-top: 30px;
            display: none;
        }
        
        .video-container.show {
            display: block;
        }
        
        video {
            width: 100%;
            max-width: 800px;
            border-radius: 10px;
            max-height: 500px;
            object-fit: contain;
            background: #000;
            margin: 0 auto;
            display: block;
        }
        
        .result-info {
            margin-top: 15px;
            padding: 15px;
            background: #e9ecef;
            border-radius: 8px;
        }
        
        .result-info p {
            margin-bottom: 8px;
        }
        
        .download-btn {
            display: inline-block;
            margin-top: 15px;
            padding: 12px 30px;
            background: #28a745;
            color: white;
            text-decoration: none;
            border-radius: 8px;
            font-weight: 600;
            transition: background 0.3s;
        }
        
        .download-btn:hover {
            background: #218838;
        }
        
        .progress-container {
            margin-top: 20px;
            display: none;
        }
        
        .progress-container.show {
            display: block;
        }
        
        .progress-bar {
            width: 100%;
            height: 20px;
            background: #e0e0e0;
            border-radius: 10px;
            overflow: hidden;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            width: 0%;
            transition: width 0.3s;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 0.9em;
            font-weight: 600;
        }
        
        .history-container {
            margin-top: 40px;
            padding-top: 20px;
            border-top: 2px solid #e0e0e0;
        }
        
        .history-container h3 {
            color: #333;
            margin-bottom: 15px;
        }
        
        .history-list {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 15px;
        }
        
        .history-item {
            background: #f8f9fa;
            border: 1px solid #e0e0e0;
            border-radius: 8px;
            padding: 10px;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        
        .history-item:hover {
            transform: translateY(-3px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.15);
        }
        
        .history-item video {
            width: 100%;
            border-radius: 6px;
            background: #000;
        }
        
        .history-item p {
            margin-top: 8px;
            font-size: 0.85em;
            color: #555;
            word-break: break-all;
        }
        
        .history-empty {
            color: #999;
            text-align: center;
            padding: 20px;
            font-style: italic;
        }
        
        .refresh-btn {
            display: inline-block;
            margin-bottom: 15px;
            padding: 8px 20px;
            background: #6c757d;
            color: white;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 0.9em;
            width: auto;
        }
        
        .refresh-btn:hover {
            background: #5a6268;
        }
        
        /* Timeline styles */
        .timeline-container {
            margin-top: 20px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
            display: none;
        }
        
        .timeline-container.show {
            display: block;
        }
        
        .timeline-container h4 {
            margin-bottom: 15px;
            color: #333;
        }
        
        .timeline-bar {
            position: relative;
            width: 100%;
            height: 40px;
            background: #ff4444;
            border-radius: 8px;
            overflow: hidden;
            cursor: pointer;
            box-shadow: inset 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .timeline-segment {
            position: absolute;
            height: 100%;
            background: #28a745;
            transition: opacity 0.2s;
        }
        
        .timeline-segment:hover {
            opacity: 0.8;
        }
        
        .timeline-cursor {
            position: absolute;
            top: -5px;
            width: 3px;
            height: 50px;
            background: #333;
            pointer-events: none;
            display: none;
        }
        
        .timeline-cursor.show {
            display: block;
        }
        
        .timeline-labels {
            display: flex;
            justify-content: space-between;
            margin-top: 8px;
            font-size: 0.85em;
            color: #666;
        }
        
        .timeline-legend {
            display: flex;
            gap: 20px;
            margin-top: 15px;
            font-size: 0.9em;
        }
        
        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .legend-color {
            width: 20px;
            height: 20px;
            border-radius: 4px;
        }
        
        .legend-red {
            background: #ff4444;
        }
        
        .legend-green {
            background: #28a745;
        }
        
        .timeline-stats {
            margin-top: 15px;
            padding: 10px;
            background: white;
            border-radius: 8px;
            font-size: 0.9em;
        }
        
        .timeline-stats p {
            margin-bottom: 5px;
        }
        
        .excel-download-btn {
            display: inline-block;
            margin-top: 15px;
            padding: 10px 25px;
            background: #217346;
            color: white;
            text-decoration: none;
            border-radius: 8px;
            font-weight: 600;
            transition: background 0.3s;
        }
        
        .excel-download-btn:hover {
            background: #1a5c38;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎬 YOLOE Local Segmentation</h1>
        
        <div class="form-group">
            <label for="videoFile">Upload Video:</label>
            <input type="file" id="videoFile" accept="video/*" required>
        </div>
        
        <div class="form-group">
            <label for="animalName">Animal Name:</label>
            <input type="text" id="animalName" placeholder="e.g., panda, elephant, dog..." required>
        </div>
        
        <div class="form-group">
            <label for="minGapFrames">Ignore Short Gaps (frames without detection):</label>
            <input type="number" id="minGapFrames" min="0" max="100" value="5" placeholder="e.g., 5">
            <small style="color: #666; font-size: 0.85em;">If a gap without detection is shorter than this, it will be treated as detected (default: 5)</small>
        </div>
        
        <button id="segmentBtn" onclick="startSegmentation()">Start Segmentation</button>
        
        <div id="status" class="status"></div>
        
        <div id="progressContainer" class="progress-container">
            <label>Processing Progress:</label>
            <div class="progress-bar">
                <div id="progressFill" class="progress-fill">0%</div>
            </div>
            <p id="progressText" style="text-align: center; margin-top: 10px; color: #666;">0%</p>
        </div>
        
        <div id="resultContainer" class="video-container">
            <h3>Segmentation Result:</h3>
            <video id="resultVideo" controls></video>
            <div class="result-info">
                <p><strong>Input Video:</strong> <span id="inputVideoName"></span></p>
                <p><strong>Animal Detected:</strong> <span id="animalNameDisplay"></span></p>
                <p><strong>Output File:</strong> <span id="outputFileName"></span></p>
            </div>
            <a id="downloadBtn" class="download-btn" href="#" download>Download Segmented Video</a>
        </div>
        
        <div id="timelineContainer" class="timeline-container">
            <h4>📊 Detection Timeline</h4>
            <div class="timeline-bar" id="timelineBar">
                <div class="timeline-cursor" id="timelineCursor"></div>
            </div>
            <div class="timeline-labels">
                <span id="timelineStart">0:00</span>
                <span id="timelineEnd">0:00</span>
            </div>
            <div class="timeline-legend">
                <div class="legend-item">
                    <div class="legend-color legend-red"></div>
                    <span>No Animal Detected</span>
                </div>
                <div class="legend-item">
                    <div class="legend-color legend-green"></div>
                    <span>Animal Detected</span>
                </div>
            </div>
            <div class="timeline-stats" id="timelineStats"></div>
            <a id="excelDownloadBtn" class="excel-download-btn" href="#" download>📊 Download Excel Report</a>
        </div>
        
        <div class="history-container">
            <h3>📁 Past Segmentation Results</h3>
            <button class="refresh-btn" onclick="loadHistory()">🔄 Refresh History</button>
            <div id="historyList" class="history-list">
                <p class="history-empty">Loading history...</p>
            </div>
        </div>
    </div>
    
    <script>
        async function startSegmentation() {
            const videoFile = document.getElementById('videoFile').files[0];
            const animalName = document.getElementById('animalName').value.trim();
            const minGapFrames = parseInt(document.getElementById('minGapFrames').value) || 5;
            const statusDiv = document.getElementById('status');
            const segmentBtn = document.getElementById('segmentBtn');
            const resultContainer = document.getElementById('resultContainer');
            
            // Validation
            if (!videoFile) {
                showStatus('Please select a video file.', 'error');
                return;
            }
            
            if (!animalName) {
                showStatus('Please enter an animal name.', 'error');
                return;
            }
            
            // Disable button and show loading
            segmentBtn.disabled = true;
            segmentBtn.textContent = 'Processing...';
            resultContainer.classList.remove('show');
            
            // Create form data
            const formData = new FormData();
            formData.append('video', videoFile);
            formData.append('animal', animalName);
            
            try {
                // Upload video
                showStatus('Uploading video...', 'info');
                const uploadResponse = await fetch('/api/upload', {
                    method: 'POST',
                    body: formData
                });
                
                const uploadData = await uploadResponse.json();
                
                if (!uploadResponse.ok) {
                    throw new Error(uploadData.error || 'Upload failed');
                }
                
                showStatus('Video uploaded successfully. Running segmentation...', 'info');
                
                // Show progress container
                const progressContainer = document.getElementById('progressContainer');
                const progressFill = document.getElementById('progressFill');
                const progressText = document.getElementById('progressText');
                progressContainer.classList.add('show');
                
                // Start progress polling
                const progressInterval = startProgressPolling(uploadData.video_name, progressFill, progressText);
                
                // Run segmentation
                const segmentResponse = await fetch('/api/segment', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({
                        video_name: uploadData.video_name,
                        animal: animalName,
                        min_gap_frames: minGapFrames
                    })
                });
                
                // Wait for segmentation to complete
                const segmentData = await segmentResponse.json();
                
                // Stop progress polling
                clearInterval(progressInterval);
                
                if (!segmentResponse.ok) {
                    throw new Error(segmentData.error || 'Segmentation failed');
                }
                
                // Hide progress container
                progressContainer.classList.remove('show');
                
                // Show results
                showStatus('Segmentation completed successfully!', 'success');
                showResult(segmentData);
                
            } catch (error) {
                showStatus('Error: ' + error.message, 'error');
            } finally {
                segmentBtn.disabled = false;
                segmentBtn.textContent = 'Start Segmentation';
            }
        }
        
        // Progress polling function
        function startProgressPolling(videoName, progressFill, progressText) {
            let lastProgress = 0;
            
            return setInterval(async function() {
                try {
                    const response = await fetch('/api/get_progress/' + videoName);
                    const data = await response.json();
                    
                    if (data.progress !== undefined && data.progress > lastProgress) {
                        lastProgress = data.progress;
                        progressFill.style.width = lastProgress + '%';
                        progressText.textContent = lastProgress + '%';
                    }
                    
                    // Stop if progress is 100%
                    if (data.progress >= 100) {
                        clearInterval(this);
                    }
                } catch (error) {
                    console.error('Error getting progress:', error);
                }
            }, 500); // Check every 500ms
        }
        
        function showStatus(message, type) {
            const statusDiv = document.getElementById('status');
            statusDiv.textContent = message;
            statusDiv.className = 'status show ' + type;
        }
        
        function showResult(data) {
            const resultContainer = document.getElementById('resultContainer');
            const resultVideo = document.getElementById('resultVideo');
            const inputVideoName = document.getElementById('inputVideoName');
            const animalNameDisplay = document.getElementById('animalNameDisplay');
            const outputFileName = document.getElementById('outputFileName');
            const downloadBtn = document.getElementById('downloadBtn');
            const excelDownloadBtn = document.getElementById('excelDownloadBtn');
            
            inputVideoName.textContent = data.input_video;
            animalNameDisplay.textContent = data.animal;
            outputFileName.textContent = data.output_file;
            
            // Set video source with cache-busting timestamp
            const videoUrl = '/segmented_video/' + data.output_file + '?t=' + Date.now();
            resultVideo.src = videoUrl;
            
            // Load the video
            resultVideo.load();
            
            // Set download link
            downloadBtn.href = videoUrl;
            
            // Set Excel download link
            if (data.excel_file) {
                excelDownloadBtn.href = '/download_excel/' + data.excel_file;
                excelDownloadBtn.style.display = 'inline-block';
            } else {
                excelDownloadBtn.style.display = 'none';
            }
            
            resultContainer.classList.add('show');
            
            // Show timeline
            if (data.timeline_data) {
                showTimeline(data.timeline_data, resultVideo);
            } else if (data.timeline_file) {
                // Load timeline from file (for history items)
                fetch('/api/timeline/' + data.timeline_file)
                    .then(r => r.json())
                    .then(timelineData => showTimeline(timelineData, resultVideo))
                    .catch(err => console.error('Error loading timeline:', err));
            }
            
            // Refresh history to show the new result
            loadHistory();
        }
        
        function showTimeline(timelineData, videoElement) {
            const timelineContainer = document.getElementById('timelineContainer');
            const timelineBar = document.getElementById('timelineBar');
            const timelineCursor = document.getElementById('timelineCursor');
            const timelineStart = document.getElementById('timelineStart');
            const timelineEnd = document.getElementById('timelineEnd');
            const timelineStats = document.getElementById('timelineStats');
            
            // Validate timeline data
            if (!timelineData || !timelineData.segments || !timelineData.duration) {
                timelineContainer.classList.remove('show');
                return;
            }
            
            // Clear existing segments (keep cursor)
            const existingSegments = timelineBar.querySelectorAll('.timeline-segment');
            existingSegments.forEach(s => s.remove());
            
            const duration = timelineData.duration;
            
            // Format time helper
            function formatTime(sec) {
                const m = Math.floor(sec / 60);
                const s = (sec % 60).toFixed(1);
                return m + ':' + s.padStart(4, '0');
            }
            
            // Set labels
            timelineStart.textContent = formatTime(0);
            timelineEnd.textContent = formatTime(duration);
            
            // Add segments
            timelineData.segments.forEach(function(seg) {
                if (seg.detected) {
                    const segment = document.createElement('div');
                    segment.className = 'timeline-segment';
                    const leftPercent = (seg.start / duration) * 100;
                    const widthPercent = ((seg.end - seg.start) / duration) * 100;
                    segment.style.left = leftPercent + '%';
                    segment.style.width = widthPercent + '%';
                    segment.title = formatTime(seg.start) + ' - ' + formatTime(seg.end) + ' (Detected)';
                    timelineBar.appendChild(segment);
                }
            });
            
            // Show stats
            const detectionCount = timelineData.detection_count;
            const totalCount = timelineData.total_count;
            const detectionPercent = totalCount > 0 ? ((detectionCount / totalCount) * 100).toFixed(1) : 0;
            const detectionDuration = timelineData.segments
                .filter(s => s.detected)
                .reduce((sum, s) => sum + (s.end - s.start), 0);
            
            timelineStats.innerHTML = 
                '<p><strong>Animal:</strong> ' + timelineData.animal + '</p>' +
                '<p><strong>FPS:</strong> ' + timelineData.fps.toFixed(2) + '</p>' +
                '<p><strong>Total Duration:</strong> ' + formatTime(duration) + '</p>' +
                '<p><strong>Frames with Detection:</strong> ' + detectionCount + ' / ' + totalCount + ' (' + detectionPercent + '%)</p>' +
                '<p><strong>Time with Detection:</strong> ' + formatTime(detectionDuration) + '</p>';
            
            // Show timeline
            timelineContainer.classList.add('show');
            
            // Sync cursor with video playback
            videoElement.ontimeupdate = function() {
                const currentTime = videoElement.currentTime;
                const percent = (currentTime / duration) * 100;
                timelineCursor.style.left = percent + '%';
                timelineCursor.classList.add('show');
            };
            
            // Click on timeline to seek
            timelineBar.onclick = function(e) {
                const rect = timelineBar.getBoundingClientRect();
                const x = e.clientX - rect.left;
                const percent = x / rect.width;
                videoElement.currentTime = percent * duration;
            };
        }
        
        // Load history of past segmentation results
        async function loadHistory() {
            const historyList = document.getElementById('historyList');
            historyList.innerHTML = '<p class="history-empty">Loading history...</p>';
            
            try {
                const response = await fetch('/api/history');
                const data = await response.json();
                
                if (!data.success || data.videos.length === 0) {
                    historyList.innerHTML = '<p class="history-empty">No past segmentation results found.</p>';
                    return;
                }
                
                historyList.innerHTML = '';
                
                data.videos.forEach(function(video) {
                    const item = document.createElement('div');
                    item.className = 'history-item';
                    
                    const videoEl = document.createElement('video');
                    videoEl.controls = true;
                    videoEl.preload = 'metadata';
                    videoEl.src = '/segmented_video/' + video.filename;
                    
                    const info = document.createElement('p');
                    info.innerHTML = '<strong>' + video.animal + '</strong><br>' + 
                                     video.filename + '<br>' +
                                     '<small>' + video.date + '</small><br>' +
                                     '<small>' + video.size + '</small>';
                    
                    item.appendChild(videoEl);
                    item.appendChild(info);
                    
                    // Click to load in main player
                    item.addEventListener('click', function() {
                        const resultVideo = document.getElementById('resultVideo');
                        const resultContainer = document.getElementById('resultContainer');
                        const inputVideoName = document.getElementById('inputVideoName');
                        const animalNameDisplay = document.getElementById('animalNameDisplay');
                        const outputFileName = document.getElementById('outputFileName');
                        const downloadBtn = document.getElementById('downloadBtn');
                        const excelDownloadBtn = document.getElementById('excelDownloadBtn');
                        
                        inputVideoName.textContent = 'N/A (from history)';
                        animalNameDisplay.textContent = video.animal;
                        outputFileName.textContent = video.filename;
                        resultVideo.src = '/segmented_video/' + video.filename;
                        resultVideo.load();
                        downloadBtn.href = '/segmented_video/' + video.filename;
                        resultContainer.classList.add('show');
                        resultContainer.scrollIntoView({ behavior: 'smooth' });
                        
                        // Try to load timeline and Excel for this video
                        const sessionId = video.filename.replace('segmented_', '').replace('.mp4', '');
                        const timelineFile = 'timeline_' + sessionId + '.json';
                        const excelFile = 'detection_' + sessionId + '.xlsx';
                        
                        // Load timeline
                        fetch('/api/timeline/' + timelineFile)
                            .then(r => r.json())
                            .then(timelineData => showTimeline(timelineData, resultVideo))
                            .catch(err => {
                                console.error('Error loading timeline:', err);
                                document.getElementById('timelineContainer').classList.remove('show');
                            });
                        
                        // Set Excel download link
                        fetch('/download_excel/' + excelFile, { method: 'HEAD' })
                            .then(r => {
                                if (r.ok) {
                                    excelDownloadBtn.href = '/download_excel/' + excelFile;
                                    excelDownloadBtn.style.display = 'inline-block';
                                } else {
                                    excelDownloadBtn.style.display = 'none';
                                }
                            })
                            .catch(() => { excelDownloadBtn.style.display = 'none'; });
                    });
                    
                    historyList.appendChild(item);
                });
                
            } catch (error) {
                historyList.innerHTML = '<p class="history-empty">Error loading history: ' + error.message + '</p>';
            }
        }
        
        // Load history when page loads
        window.addEventListener('load', loadHistory);
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    """Render the main web page"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/history')
def get_history():
    """Get list of all past segmented videos"""
    try:
        videos = []
        
        # Find all segmented video files in the output directory
        for file_path in OUTPUT_DIR.glob('segmented_*.mp4'):
            stat = file_path.stat()
            
            # Get file info
            filename = file_path.name
            size_bytes = stat.st_size
            mod_time = stat.st_mtime
            
            # Format size
            if size_bytes < 1024:
                size_str = f"{size_bytes} B"
            elif size_bytes < 1024 * 1024:
                size_str = f"{size_bytes / 1024:.1f} KB"
            else:
                size_str = f"{size_bytes / (1024 * 1024):.1f} MB"
            
            # Format date
            from datetime import datetime
            date_str = datetime.fromtimestamp(mod_time).strftime('%Y-%m-%d %H:%M')
            
            # Try to extract animal name from metadata file
            animal_name = 'unknown'
            meta_path = file_path.with_suffix('.meta.json')
            if meta_path.exists():
                try:
                    import json as json_mod
                    with open(meta_path, 'r') as f:
                        meta = json_mod.load(f)
                        animal_name = meta.get('animal', 'unknown')
                except:
                    pass
            
            videos.append({
                'filename': filename,
                'animal': animal_name,
                'date': date_str,
                'size': size_str
            })
        
        # Sort by date (newest first)
        videos.sort(key=lambda x: x['date'], reverse=True)
        
        return jsonify({
            'success': True,
            'videos': videos
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/upload', methods=['POST'])
def upload_video():
    """Handle video upload"""
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        video_file = request.files['video']
        if video_file.filename == '':
            return jsonify({'error': 'No video file selected'}), 400
        
        # Generate unique filename
        unique_id = uuid.uuid4().hex[:8]
        original_name = Path(video_file.filename).stem
        extension = Path(video_file.filename).suffix.lower()
        
        # Validate video extension
        valid_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
        if extension not in valid_extensions:
            return jsonify({'error': f'Invalid video format. Supported formats: {", ".join(valid_extensions)}'}), 400
        
        # Save video
        video_filename = f"upload_{unique_id}{extension}"
        video_path = OUTPUT_DIR / video_filename
        
        # Save the file
        video_file.save(str(video_path))
        
        # Verify file was saved
        if not video_path.exists():
            return jsonify({'error': 'Failed to save video file'}), 500
        
        return jsonify({
            'success': True,
            'video_name': video_filename,
            'video_path': str(video_path)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def merge_short_gaps(segments, min_gap_frames=5):
    """
    Merge short "not detected" segments if they are <= min_gap_frames frames.
    These short gaps are likely just flickering detections, not actual absences.
    """
    if not segments or min_gap_frames <= 0:
        return segments
    
    # First pass: merge short gaps backward into previous detected segment
    merged = []
    for seg in segments:
        if seg['detected']:
            merged.append(seg)
        else:
            seg_frames = seg['end_frame'] - seg['start_frame'] + 1
            if seg_frames <= min_gap_frames and merged and merged[-1]['detected']:
                # Extend previous detected segment to cover this gap
                merged[-1]['end'] = seg['end']
                merged[-1]['end_frame'] = seg['end_frame']
            else:
                merged.append(seg)
    
    # Second pass: merge short gaps forward into next detected segment
    final = []
    i = 0
    while i < len(merged):
        seg = merged[i]
        if not seg['detected']:
            seg_frames = seg['end_frame'] - seg['start_frame'] + 1
            # Check if next segment is detected AND this gap is short
            if i + 1 < len(merged) and merged[i+1]['detected'] and seg_frames <= min_gap_frames:
                # Merge this gap with the next detected segment
                if final and final[-1]['detected']:
                    # Already merged with previous; just skip
                    i += 1
                    continue
                else:
                    # Create a merged segment that includes the gap
                    combined = {
                        'start': seg['start'],
                        'end': merged[i+1]['end'],
                        'start_frame': seg['start_frame'],
                        'end_frame': merged[i+1]['end_frame'],
                        'detected': True
                    }
                    final.append(combined)
                    i += 2
                    continue
        final.append(seg)
        i += 1
    
    return final

@app.route('/api/segment', methods=['POST'])
def segment_video():
    """Handle segmentation request - save to folder but serve via streaming endpoint"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        video_name = data.get('video_name')
        animal = data.get('animal', 'animal')
        min_gap_frames = int(data.get('min_gap_frames', 5))
        
        if not video_name:
            return jsonify({'error': 'No video name provided'}), 400
        
        # Build full video path
        video_path = OUTPUT_DIR / video_name
        
        # Check if video exists
        if not video_path.exists():
            return jsonify({'error': f'Video file not found: {video_name}'}), 404
        
        # Load YOLOE model
        print(f"✅ Loading YOLOE model from: {MODEL_PATH}")
        model = YOLOE(str(MODEL_PATH))
        
        # Set detection class
        model.set_classes([animal])
        print(f"✅ Detecting class: {animal}")
        
        print(f"✅ Processing video: {video_path}")
        
        # Open video file
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return jsonify({'error': 'Failed to open video file'}), 400
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Create output video path
        session_id = uuid.uuid4().hex[:8]
        output_filename = f"segmented_{session_id}.mp4"
        output_path = OUTPUT_DIR / output_filename
        
        # Use avc1 (H.264) codec for browser compatibility
        # Write to a temporary file first, then convert with ffmpeg for best compatibility
        temp_output = OUTPUT_DIR / f"temp_{session_id}.mp4"
        
        # Try avc1 (H.264) first, fall back to mp4v if not available
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(str(temp_output), fourcc, fps, (width, height))
        
        if not out.isOpened():
            print("⚠️  avc1 codec not available, falling back to mp4v")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(temp_output), fourcc, fps, (width, height))
        
        if not out.isOpened():
            cap.release()
            return jsonify({'error': 'Failed to create output video'}), 500
        
        print(f"✅ Output video will be saved to: {output_path}")
        
        # Process each frame with progress updates
        frame_count = 0
        progress_interval = max(1, total_frames // 10)  # Update every 10%
        last_progress = 0
        
        # Track detection timestamps for Excel and timeline
        detection_data = []  # List of {frame, time_sec, time_str, detected, confidence}
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Calculate time in video
            time_sec = frame_count / fps if fps > 0 else 0
            
            # Run YOLOE prediction on this frame
            results = model.predict(
                source=frame,
                conf=0.15,
                verbose=False
            )
            
            # Get the annotated frame
            annotated_frame = results[0].plot()
            
            # Check if animal was detected
            detected = len(results[0].boxes) > 0
            confidence = 0.0
            if detected:
                # Get max confidence
                confidence = float(results[0].boxes.conf.max())
            
            # Format time as MM:SS.mmm
            minutes = int(time_sec // 60)
            seconds = time_sec % 60
            time_str = f"{minutes:02d}:{seconds:06.3f}"
            
            # Store detection data
            detection_data.append({
                'frame': frame_count,
                'time_sec': round(time_sec, 3),
                'time_str': time_str,
                'detected': detected,
                'confidence': round(confidence, 3)
            })
            
            # Write frame to output video
            out.write(annotated_frame)
            
            # Update progress for every progress_interval frames
            if frame_count % progress_interval == 0 or frame_count == total_frames:
                progress = int((frame_count / total_frames) * 100)
                
                # Only update if progress changed
                if progress != last_progress:
                    print(f"Progress: {progress}% ({frame_count}/{total_frames})")
                    
                    # Update progress in store
                    try:
                        with progress_lock:
                            progress_store[video_name] = {
                                'progress': progress,
                                'frame_count': frame_count,
                                'total_frames': total_frames
                            }
                    except Exception as e:
                        print(f"Could not update progress: {e}")
                    
                    last_progress = progress
        
        # Release resources
        cap.release()
        out.release()
        
        # Convert video to H.264 using ffmpeg for browser compatibility
        # Browsers require H.264 codec - OpenCV's mp4v/avc1 may not always produce browser-compatible files
        print(f"✅ Converting video to H.264 for browser compatibility...")
        import subprocess
        try:
            ffmpeg_cmd = [
                'ffmpeg', '-y',
                '-i', str(temp_output),
                '-c:v', 'libx264',
                '-preset', 'fast',
                '-crf', '23',
                '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart',
                '-an',  # no audio
                str(output_path)
            ]
            result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, timeout=600)
            
            if result.returncode != 0:
                print(f"⚠️  ffmpeg conversion failed: {result.stderr[:500]}")
                # Fall back to the temp file if ffmpeg fails
                if temp_output.exists():
                    temp_output.rename(output_path)
            else:
                print(f"✅ Video converted to H.264 successfully")
                # Clean up temp file
                if temp_output.exists():
                    temp_output.unlink()
        except FileNotFoundError:
            print("⚠️  ffmpeg not found, using original video file")
            if temp_output.exists():
                temp_output.rename(output_path)
        except Exception as e:
            print(f"⚠️  Error during ffmpeg conversion: {e}")
            if temp_output.exists() and not output_path.exists():
                temp_output.rename(output_path)
        
        # Delete the uploaded video file
        try:
            if video_path.exists():
                video_path.unlink()
                print(f"✅ Uploaded video deleted: {video_name}")
        except Exception as e:
            print(f"⚠️  Could not delete uploaded video: {e}")
        
        print(f"✅ Segmentation completed! Processed {frame_count} frames.")
        print(f"✅ Output saved to: {output_path}")
        
        # Save metadata file (animal name, date, etc.) for history
        try:
            import json as json_mod
            from datetime import datetime
            meta_path = output_path.with_suffix('.meta.json')
            meta_data = {
                'animal': animal,
                'input_video': video_name,
                'output_file': output_filename,
                'frames_processed': frame_count,
                'total_frames': total_frames,
                'fps': fps,
                'width': width,
                'height': height,
                'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            with open(meta_path, 'w') as f:
                json_mod.dump(meta_data, f, indent=2)
            print(f"✅ Metadata saved to: {meta_path}")
        except Exception as e:
            print(f"⚠️  Could not save metadata: {e}")
        
        # Save detection data to Excel file
        excel_filename = f"detection_{session_id}.xlsx"
        excel_path = OUTPUT_DIR / excel_filename
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill, Alignment
            
            wb = Workbook()
            ws = wb.active
            ws.title = "Detection Results"
            
            # Header styling
            header_font = Font(bold=True, color="FFFFFF")
            header_fill = PatternFill(start_color="667eea", end_color="667eea", fill_type="solid")
            detected_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
            not_detected_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
            
            # Write headers
            headers = ['Frame', 'Time (seconds)', 'Time (MM:SS.mmm)', 'Animal Detected', 'Confidence']
            for col, header in enumerate(headers, 1):
                cell = ws.cell(row=1, column=col, value=header)
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal='center')
            
            # Write detection data
            for row_idx, data in enumerate(detection_data, 2):
                ws.cell(row=row_idx, column=1, value=data['frame'])
                ws.cell(row=row_idx, column=2, value=data['time_sec'])
                ws.cell(row=row_idx, column=3, value=data['time_str'])
                detected_cell = ws.cell(row=row_idx, column=4, value="Yes" if data['detected'] else "No")
                ws.cell(row=row_idx, column=5, value=data['confidence'])
                
                # Color the row based on detection
                fill = detected_fill if data['detected'] else not_detected_fill
                for col in range(1, 6):
                    ws.cell(row=row_idx, column=col).fill = fill
            
            # Auto-adjust column widths
            for col in ws.columns:
                max_length = max(len(str(cell.value)) for cell in col)
                ws.column_dimensions[col[0].column_letter].width = max_length + 2
            
            wb.save(str(excel_path))
            print(f"✅ Detection data saved to Excel: {excel_path}")
        except Exception as e:
            print(f"⚠️  Could not save Excel file: {e}")
            excel_filename = None
        
        # Save timeline data as JSON for the frontend
        timeline_filename = f"timeline_{session_id}.json"
        timeline_path = OUTPUT_DIR / timeline_filename
        try:
            # Compress timeline data: group consecutive frames with same detection status
            timeline_segments = []
            if detection_data:
                current_status = detection_data[0]['detected']
                segment_start = detection_data[0]['time_sec']
                segment_start_frame = detection_data[0]['frame']
                
                for i in range(1, len(detection_data)):
                    if detection_data[i]['detected'] != current_status:
                        # Status changed, save segment
                        timeline_segments.append({
                            'start': round(segment_start, 3),
                            'end': round(detection_data[i]['time_sec'], 3),
                            'start_frame': segment_start_frame,
                            'end_frame': detection_data[i]['frame'] - 1,
                            'detected': current_status
                        })
                        current_status = detection_data[i]['detected']
                        segment_start = detection_data[i]['time_sec']
                        segment_start_frame = detection_data[i]['frame']
                
                # Add last segment
                timeline_segments.append({
                    'start': round(segment_start, 3),
                    'end': round(detection_data[-1]['time_sec'], 3),
                    'start_frame': segment_start_frame,
                    'end_frame': detection_data[-1]['frame'],
                    'detected': current_status
                })
            
            # Filter: merge short "not detected" gaps based on user preference
            timeline_segments = merge_short_gaps(timeline_segments, min_gap_frames)
            
            timeline_data = {
                'animal': animal,
                'fps': fps,
                'total_frames': total_frames,
                'duration': round(total_frames / fps, 3) if fps > 0 else 0,
                'segments': timeline_segments,
                'detection_count': sum(1 for d in detection_data if d['detected']),
                'total_count': len(detection_data)
            }
            
            with open(timeline_path, 'w') as f:
                json_mod.dump(timeline_data, f, indent=2)
            print(f"✅ Timeline data saved to: {timeline_path}")
        except Exception as e:
            print(f"⚠️  Could not save timeline data: {e}")
            timeline_filename = None
        
        # Final progress update
        try:
            with progress_lock:
                progress_store[video_name] = {
                    'progress': 100,
                    'frame_count': frame_count,
                    'total_frames': total_frames
                }
        except Exception as e:
            print(f"Could not update final progress: {e}")
        
        return jsonify({
            'success': True,
            'input_video': video_name,
            'animal': animal,
            'output_file': output_filename,
            'session_id': session_id,
            'frames_processed': frame_count,
            'total_frames': total_frames,
            'excel_file': excel_filename,
            'timeline_file': timeline_filename,
            'timeline_data': timeline_data if timeline_filename else None
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/get_progress/<video_name>')
def get_progress(video_name):
    """Get progress for a video"""
    try:
        with progress_lock:
            if video_name in progress_store:
                return jsonify(progress_store[video_name])
            else:
                return jsonify({'progress': 0, 'frame_count': 0, 'total_frames': 0})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/update_progress', methods=['POST'])
def update_progress():
    """Update progress for a video"""
    try:
        data = request.get_json()
        video_name = data.get('video_name')
        progress = data.get('progress', 0)
        frame_count = data.get('frame_count', 0)
        total_frames = data.get('total_frames', 0)
        
        if not video_name:
            return jsonify({'error': 'Missing video_name'}), 400
        
        with progress_lock:
            if video_name not in progress_store:
                progress_store[video_name] = {
                    'progress': 0,
                    'frame_count': 0,
                    'total_frames': 0
                }
            progress_store[video_name].update({
                'progress': progress,
                'frame_count': frame_count,
                'total_frames': total_frames
            })
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/timeline/<filename>')
def get_timeline(filename):
    """Get timeline data for a segmented video"""
    try:
        timeline_path = OUTPUT_DIR / filename
        if not timeline_path.exists():
            return jsonify({'error': f'Timeline not found: {filename}'}), 404
        
        with open(timeline_path, 'r') as f:
            import json as json_mod
            data = json_mod.load(f)
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download_excel/<filename>')
def download_excel(filename):
    """Download Excel file with detection data"""
    from flask import send_file
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        return jsonify({'error': f'File not found: {filename}'}), 404
    return send_file(
        file_path,
        as_attachment=True,
        download_name=filename,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )

@app.route('/segmented_video/<filename>')
def serve_segmented_video(filename):
    """Serve segmented video files with proper headers for browser playback"""
    from flask import send_file, request
    # Check if file exists
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        return jsonify({'error': f'File not found: {filename}'}), 404
    
    # Get range header for partial content (required for video streaming)
    range_header = request.headers.get('Range', None)
    
    if range_header:
        # Handle range requests for video streaming
        import re
        match = re.search(r'bytes=(\d+)-(\d*)', range_header)
        if match:
            start = int(match.group(1))
            end = match.group(2)
            if end:
                end = int(end)
            else:
                end = file_path.stat().st_size - 1
            
            content_length = end - start + 1
            
            response = send_file(
                file_path,
                mimetype='video/mp4',
                as_attachment=False,
                download_name=filename
            )
            response.headers['Content-Range'] = f'bytes {start}-{end}/{file_path.stat().st_size}'
            response.headers['Accept-Ranges'] = 'bytes'
            response.headers['Content-Length'] = content_length
            response.status_code = 206  # Partial content
            return response
    
    # If no range header, send full file
    return send_file(
        file_path,
        mimetype='video/mp4',
        as_attachment=False,
        download_name=filename
    )

def run_segmentation():
    """Main function to run the web server"""
    print("=" * 60)
    print("YOLOE Local Segmentation Web Platform")
    print("=" * 60)
    print(f"Server running at: http://localhost:5001")
    print(f"Web platform: http://localhost:5001")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)
    print("\nPress Ctrl+C to stop the server")
    print("\nStarting server...")
    
    app.run(host='0.0.0.0', port=5001, debug=True)

if __name__ == "__main__":
    run_segmentation()