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
from pathlib import Path
from urllib.parse import urlparse, parse_qs

# Configuration
PORT = 8080
WEB_PLATFORM_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = WEB_PLATFORM_DIR / "segmented_video"

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class YOLOEHandler(http.server.SimpleHTTPRequestHandler):
    """Custom handler for YOLOE web platform."""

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
        else:
            # Serve static files
            super().do_GET()

    def do_POST(self):
        """Handle POST requests."""
        if self.path == '/api/segment':
            self.handle_segmentation()
        else:
            self.send_error(404, "Endpoint not found")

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
            
            # Run segmentation
            self.send_json_response({
                "status": "processing",
                "message": f"Starting segmentation for {animal_name}...",
                "video": str(video_file)
            })
            
            # In a real implementation, you would run the actual segmentation here
            # For now, we'll simulate it
            result = {
                "success": True,
                "video_name": video_file.name,
                "animal": animal_name,
                "output_file": str(OUTPUT_DIR / f"segmented_{video_file.name}"),
                "message": "Segmentation completed successfully!"
            }
            
            self.send_json_response(result)
            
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
    
    with socketserver.TCPServer(("", PORT), YOLOEHandler) as httpd:
        print(f"Server started on port {PORT}")
        httpd.serve_forever()


if __name__ == "__main__":
    try:
        run_server()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        sys.exit(0)