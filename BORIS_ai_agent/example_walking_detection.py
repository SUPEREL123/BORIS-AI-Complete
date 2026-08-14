#!/usr/bin/env python3
"""
Example: Walking Detection with YOLOE

This example shows how to use the WalkingDetector class in your own code.
"""

import cv2
import numpy as np
import time
from pathlib import Path
import sys

# Add BORIS_ai_agent to path
BORIS_AI_AGENT_DIR = Path(__file__).resolve().parent
if str(BORIS_AI_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(BORIS_AI_AGENT_DIR))

from detect_walking import WalkingDetector, CONF_THRESHOLD


def example_basic_usage():
    """Basic usage example."""
    print("=" * 50)
    print("Example 1: Basic Usage")
    print("=" * 50)
    
    # Initialize detector
    model_path = BORIS_AI_AGENT_DIR / "yoloe-26l-seg.pt"
    detector = WalkingDetector(model_path, conf_threshold=CONF_THRESHOLD)
    
    # Load a frame (example with a black frame)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Detect walking
    annotated_frame, detections = detector.detect_walking(frame)
    
    print(f"Detections: {len(detections)}")
    print(f"Walking detected: {detector.is_walking(detections, 640, 480)}")
    print()


def example_video_processing():
    """Example of processing a video file."""
    print("=" * 50)
    print("Example 2: Video Processing")
    print("=" * 50)
    
    # Initialize detector
    model_path = BORIS_AI_AGENT_DIR / "yoloe-26l-seg.pt"
    detector = WalkingDetector(model_path, conf_threshold=CONF_THRESHOLD)
    
    # Example video path (replace with your video)
    video_path = BORIS_AI_AGENT_DIR / "test_video.mp4"
    
    if not video_path.exists():
        print(f"Note: Create a test video at {video_path} to run this example")
        print()
        return
    
    # Process video
    cap = cv2.VideoCapture(str(video_path))
    frame_count = 0
    walking_frames = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect walking
        _, detections = detector.detect_walking(frame)
        
        if detector.is_walking(detections, frame.shape[1], frame.shape[0]):
            walking_frames += 1
        
        frame_count += 1
        
        # Process only first 10 frames for demo
        if frame_count >= 10:
            break
    
    cap.release()
    
    print(f"Processed {frame_count} frames")
    print(f"Frames with walking: {walking_frames}")
    print()


def example_custom_detection():
    """Example of custom detection logic."""
    print("=" * 50)
    print("Example 3: Custom Detection Logic")
    print("=" * 50)
    
    # Initialize detector
    model_path = BORIS_AI_AGENT_DIR / "yoloe-26l-seg.pt"
    detector = WalkingDetector(model_path, conf_threshold=CONF_THRESHOLD)
    
    # Load a test image (replace with your image)
    image_path = BORIS_AI_AGENT_DIR / "test_image.jpg"
    
    if not image_path.exists():
        print(f"Note: Create a test image at {image_path} to run this example")
        print()
        return
    
    # Read image
    frame = cv2.imread(str(image_path))
    
    # Detect walking
    annotated_frame, detections = detector.detect_walking(frame)
    
    # Custom processing
    for i, det in enumerate(detections):
        print(f"Detection {i+1}:")
        print(f"  Class: {det['class_name']}")
        print(f"  Confidence: {det['confidence']:.2f}")
        print(f"  BBox: {det['bbox']}")
        print(f"  Area: {det['area']}")
    
    print(f"Total detections: {len(detections)}")
    print()


def example_real_time_processing():
    """Example of real-time processing with webcam."""
    print("=" * 50)
    print("Example 4: Real-time Processing")
    print("=" * 50)
    
    # Initialize detector
    model_path = BORIS_AI_AGENT_DIR / "yoloe-26l-seg.pt"
    detector = WalkingDetector(model_path, conf_threshold=CONF_THRESHOLD)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("Starting real-time processing...")
    print("Press 'q' to quit")
    print()
    
    frame_count = 0
    start_time = time.time()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect walking
        annotated_frame, detections = detector.detect_walking(frame)
        
        # Check walking
        walking_detected = detector.is_walking(detections, frame.shape[1], frame.shape[0])
        
        # Display results
        if walking_detected:
            cv2.putText(annotated_frame, "WALKING!", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow('Real-time Walking Detection', annotated_frame)
        
        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        frame_count += 1
        
        # Show FPS after 30 frames
        if frame_count == 30:
            elapsed = time.time() - start_time
            fps = frame_count / elapsed
            print(f"FPS: {fps:.2f}")
            print()
    
    cap.release()
    cv2.destroyAllWindows()


def main():
    """Run all examples."""
    import time
    
    print("\n" + "=" * 50)
    print("YOLOE Walking Detection Examples")
    print("=" * 50 + "\n")
    
    # Run examples
    example_basic_usage()
    example_video_processing()
    example_custom_detection()
    example_real_time_processing()


if __name__ == "__main__":
    main()
