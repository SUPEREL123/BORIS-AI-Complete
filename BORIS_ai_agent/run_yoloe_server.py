#!/usr/bin/env python3
"""
YOLOE Web Platform Server
A simple HTTP server to serve the YOLOE web platform with video upload and segmentation.
"""

import http.server
import socketserver
import json
import os
import subprocess
import sys
import tempfile
import shutil
import threading
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import time

# Configuration
PORT = 8080
WEB_PLATFORM_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = WEB_PLATFORM_DIR / "segmented_video"

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Add BORIS_ai_agent to path for imports
if str(WEB_PLATFORM_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_PLATFORM_DIR))

from ultralytics import YOLOE


class YOLOEHandler(http.server.SimpleHTTPRequestHandler):
    """Custom handler for YOLOE web platform."""

    def __init__(self, *args, **kwargs):
        # Set the directory to serve from
        self.directory = str(WEB_PLATFORM_DIR)
        super().__init__(*args, **kwargs)

    def do_GET(self):
        """Handle GET requests."""
        if self.path == '/':
            # Serve the HTML file
            html_path = WEB_PLATFORM_DIR / "yoloe_web_platform.html"
            if html_path.exists():
                self.send_response(200)
                self.send_header('Content-type', 'text/html; charset=utf-8')
                self.end_headers()
                with open(html_path, 'r', encoding='utf-8') as f:
                    self.wfile.write(f.read().encode('utf-8'))
            else:
                self.send_error(404, "HTML file not found")
        elif self.path == '/api/health':
            # Health check endpoint
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok"}).encode('utf-8'))
        elif self.path.startswith('/segmented_video/'):
            # Serve segmented video files
            video_file = WEB_PLATFORM_DIR / self.path.lstrip('/')
            if video_file.exists():
                self.send_response(200)
                self.send_header('Content-type', 'video/mp4')
                self.send_header('Content-Disposition', f'inline; filename="{video_file.name}"')
                self.end_headers()
                with open(video_file, 'rb') as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, "Video file not found")
        else:
            # Serve static files
            super().do_GET()

    def do_POST(self):
        """Handle POST requests."""
        if self.path == '/api/segment':
            self.handle_segmentation()
        elif self.path == '/api/upload':
            self.handle_upload()
        else:
            self.send_error(404, "Endpoint not found")

    def handle_upload(self):
        """Handle video upload."""
        content_length = int(self.headers.get('Content-Length', 0))
        
        if content_length == 0:
            self.send_json_response({"error": "No file uploaded"}, 400)
            return

        # Read the request body
        body = self.rfile.read(content_length)
        
        # Parse form data
        content_type = self.headers.get('Content-Type', '')
        
        try:
            # Save uploaded video to a permanent location in the output directory
            import uuid
            video_filename = f"upload_{uuid.uuid4().hex[:8]}.mp4"
            temp_path = OUTPUT_DIR / video_filename
            
            # Write the video file
            with open(temp_path, 'wb') as f:
                f.write(body)
            
            self.send_json_response({
                "success": True,
                "video_path": str(temp_path),
                "message": "File uploaded successfully"
            })
            
        except Exception as e:
            self.send_json_response({"error": str(e)}, 500)

    def handle_segmentation(self):
        """Handle segmentation API request."""
        content_length = int(self.headers.get('Content-Length', 0))
        
        if content_length == 0:
            self.send_json_response({"error": "No data received"}, 400)
            return

        # Read the request body
        body = self.rfile.read(content_length)
        
        # Parse form data
        content_type = self.headers.get('Content-Type', '')
        
        try:
            # Parse JSON data
            data = json.loads(body.decode('utf-8'))
            video_path = data.get('video_path')
            animal_name = data.get('animal', 'panda')
            
            if not video_path:
                self.send_json_response({"error": "Video path is required"}, 400)
                return
            
            video_file = Path(video_path)
            if not video_file.exists():
                self.send_json_response({"error": f"Video file not found: {video_path}"}, 404)
                return
            
            # Run segmentation in a separate thread to avoid blocking
            def run_segmentation():
                try:
                    # Load model
                    model_path = WEB_PLATFORM_DIR / "yoloe-26l-seg.pt"
                    if not model_path.exists():
                        print(f"❌ Model file not found: {model_path}")
                        return
                    
                    print(f"✅ Loading YOLOE model from: {model_path}")
                    model = YOLOE(str(model_path))
                    
                    # Set detection classes based on animal name
                    if animal_name:
                        model.set_classes([animal_name.lower()])
                        print(f"✅ Detecting class: {animal_name.lower()}")
                    
                    # Create output path
                    output_file = OUTPUT_DIR / f"segmented_{video_file.stem}.mp4"
                    
                    print(f"✅ Processing video: {video_file}")
                    print(f"✅ Output will be saved to: {output_file}")
                    
                    # Run prediction with save=True to save the segmented video
                    results = model.predict(
                        source=str(video_file),
                        project=str(OUTPUT_DIR),
                        name="",
                        exist_ok=True,
                        save=True,
                        conf=0.25,  # Confidence threshold
                        iou=0.7,
                        vid_stride=1,  # Process every frame
                    )
                    
                    # Find the output file
                    if output_file.exists():
                        print(f"✅ Segmented video saved: {output_file}")
                    else:
                        # Try to find the output file in the output directory
                        segmented_files = list(OUTPUT_DIR.glob("*.mp4"))
                        if segmented_files:
                            latest_file = max(segmented_files, key=lambda x: x.stat().st_mtime)
                            output_file = latest_file
                            print(f"✅ Segmented video saved: {output_file}")
                        else:
                            print("❌ No output file found after segmentation")
                            return
                    
                except Exception as e:
                    print(f"❌ Error during segmentation: {e}")
                    import traceback
                    traceback.print_exc()
            
            # Start segmentation in a new thread
            thread = threading.Thread(target=run_segmentation)
            thread.daemon = True
            thread.start()
            
            # Send immediate response
            self.send_json_response({
                "status": "processing",
                "message": f"Starting segmentation for {animal_name}...",
                "video": str(video_file)
            })
            
            # Send completion response after a delay (when segmentation is done)
            def send_completion():
                thread.join(timeout=60)  # Wait up to 60 seconds
                try:
                    # Find the output file
                    segmented_files = list(OUTPUT_DIR.glob("segmented_*.mp4"))
                    if segmented_files:
                        latest_file = max(segmented_files, key=lambda x: x.stat().st_mtime)
                        self.send_json_response({
                            "success": True,
                            "video_name": video_file.name,
                            "animal": animal_name,
                            "output_file": str(latest_file),
                            "message": "Segmentation completed successfully!",
                            "preview_path": str(latest_file)
                        })
                    else:
                        self.send_json_response({
                            "success": True,
                            "video_name": video_file.name,
                            "animal": animal_name,
                            "message": "Segmentation completed but output file not found",
                            "preview_path": str(video_file)
                        })
                except Exception as e:
                    print(f"❌ Error sending completion response: {e}")
            
            # Send completion response in another thread
            completion_thread = threading.Thread(target=send_completion)
            completion_thread.daemon = True
            completion_thread.start()
            
        except json.JSONDecodeError:
            self.send_json_response({"error": "Invalid JSON data"}, 400)
        except Exception as e:
            self.send_json_response({"error": str(e)}, 500)

    def send_json_response(self, data, status=200):
        """Send JSON response."""
        self.send_response(status)
        self.send_header('Content-type', 'application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))

    def log_message(self, format, *args):
        """Log requests."""
        print(f"[{self.log_date_time_string()}] {format % args}")


def run_server():
    """Run the YOLOE web platform server."""
    print("=" * 60)
    print("YOLOE Web Platform Server")
    print("=" * 60)
    print(f"Server running at: http://localhost:{PORT}")
    print(f"Web platform: http://localhost:{PORT}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)
    print("\nPress Ctrl+C to stop the server\n")
    
    # Clean up old uploaded files
    cleanup_old_files()
    
    with socketserver.TCPServer(("", PORT), YOLOEHandler) as httpd:
        print(f"Server started on port {PORT}")
        httpd.serve_forever()


def cleanup_old_files():
    """Clean up old uploaded files (older than 1 hour)."""
    import time
    import glob
    
    current_time = time.time()
    one_hour_ago = current_time - 3600  # 1 hour in seconds
    
    # Clean up old uploaded videos
    for file_path in glob.glob(str(WEB_PLATFORM_DIR / "segmented_video" / "upload_*.mp4")):
        try:
            file_time = os.path.getmtime(file_path)
            if file_time < one_hour_ago:
                os.remove(file_path)
                print(f"🗑️  Cleaned up old file: {file_path}")
        except Exception as e:
            print(f"⚠️  Could not clean up {file_path}: {e}")


if __name__ == "__main__":
    try:
        run_server()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        sys.exit(0)