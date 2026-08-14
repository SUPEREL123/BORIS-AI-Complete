#!/usr/bin/env python3
"""
Simple test script for walking detection using YOLOE.

This script demonstrates how to use the WalkingDetector class
to detect walking actions in a video or image.
"""

import cv2
import numpy as np
from pathlib import Path
import sys

# Add BORIS_ai_agent to path
BORIS_AI_AGENT_DIR = Path(__file__).resolve().parent
if str(BORIS_AI_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(BORIS_AI_AGENT_DIR))

from detect_walking import WalkingDetector, CONF_THRESHOLD


def test_with_webcam():
    """Test walking detection with webcam."""
    print("Testing walking detection with webcam...")
    print("Press 'q' to quit")
    
    # Initialize detector
    model_path = BORIS_AI_AGENT_DIR / "yoloe-26l-seg.pt"
    detector = WalkingDetector(model_path, conf_threshold=CONF_THRESHOLD)
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("Webcam opened successfully. Start walking in front of the camera!")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect walking
        annotated_frame, detections = detector.detect_walking(frame)
        
        # Check if walking is detected
        walking_detected = detector.is_walking(detections, frame.shape[1], frame.shape[0])
        
        # Display status
        if walking_detected:
            status_text = "WALKING DETECTED!"
            status_color = (0, 255, 0)  # Green
        else:
            status_text = "No walking detected"
            status_color = (0, 0, 255)  # Red
        
        # Add status to frame
        cv2.putText(annotated_frame, status_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        
        # Add detection count
        det_count = f"Detections: {len(detections)}"
        cv2.putText(annotated_frame, det_count, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow('Walking Detection Test', annotated_frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Test completed!")


def test_with_image(image_path: str):
    """Test walking detection with a single image."""
    print(f"Testing walking detection with image: {image_path}")
    
    # Initialize detector
    model_path = BORIS_AI_AGENT_DIR / "yoloe-26l-seg.pt"
    detector = WalkingDetector(model_path, conf_threshold=CONF_THRESHOLD)
    
    # Read image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not load image: {image_path}")
        return
    
    # Detect walking
    annotated_frame, detections = detector.detect_walking(frame)
    
    # Check if walking is detected
    walking_detected = detector.is_walking(detections, frame.shape[1], frame.shape[0])
    
    # Display status
    if walking_detected:
        status_text = "WALKING DETECTED!"
        status_color = (0, 255, 0)  # Green
    else:
        status_text = "No walking detected"
        status_color = (0, 0, 255)  # Red
    
    # Add status to frame
    cv2.putText(annotated_frame, status_text, (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
    
    # Add detection count
    det_count = f"Detections: {len(detections)}"
    cv2.putText(annotated_frame, det_count, (10, 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Show result
    cv2.imshow('Walking Detection Result', annotated_frame)
    print(f"Press any key to close... (Found {len(detections)} detections)")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print("Test completed!")


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test Walking Detection')
    parser.add_argument('--webcam', action='store_true', help='Test with webcam')
    parser.add_argument('--image', type=str, default=None, help='Test with image file')
    
    args = parser.parse_args()
    
    if args.webcam:
        test_with_webcam()
    elif args.image:
        test_with_image(args.image)
    else:
        # Default: test with webcam
        print("No test mode specified. Using webcam test.")
        print("Run with --webcam for webcam test or --image <path> for image test")
        test_with_webcam()


if __name__ == "__main__":
    main()
