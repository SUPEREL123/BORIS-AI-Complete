#!/usr/bin/env python3
"""
Animal Motion Detection using YOLOE

This script detects animal walking/motion in videos using:
1. YOLOE for animal segmentation (segmentation mask)
2. Motion tracking within the segmented region to detect walking

It detects any animal (no need to specify type) and tracks motion
within the animal's segmented area to determine if it's walking.
"""

import cv2
import numpy as np
from pathlib import Path
import sys
import argparse
import time
from typing import Tuple, List, Optional, Dict

# Add BORIS_ai_agent to path
BORIS_AI_AGENT_DIR = Path(__file__).resolve().parent
if str(BORIS_AI_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(BORIS_AI_AGENT_DIR))

from ultralytics import YOLOE


# Confidence threshold for detection
CONF_THRESHOLD = 0.1

# Motion detection parameters
MOTION_THRESHOLD = 15  # Pixel difference threshold for motion
MIN_MOTION_AREA = 500  # Minimum area of motion to consider as walking


class AnimalMotionDetector:
    """Detect animal walking using YOLOE segmentation + motion tracking."""

    def __init__(self, model_path: Path, conf_threshold: float = CONF_THRESHOLD):
        """
        Initialize the animal motion detector.

        Args:
            model_path: Path to the YOLOE model
            conf_threshold: Confidence threshold for detections
        """
        print(f"Loading YOLOE model from {model_path}...")
        self.model = YOLOE(str(model_path))
        self.conf_threshold = conf_threshold

        # Use generic "animal" prompt - we don't care about species
        self.model.set_classes(["animal"])
        print("Model loaded! Detecting: any animal")

        # Store previous frame for motion detection
        self.prev_frame = None
        self.prev_mask = None

    def detect_animal(self, frame: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Detect animal in frame and return segmentation mask.

        Args:
            frame: Input frame (BGR format)

        Returns:
            Tuple of (annotated frame, animal mask or None)
        """
        # Run inference
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            verbose=False
        )

        annotated_frame = frame.copy()
        animal_mask = None

        if results and results[0].masks is not None and len(results[0].masks) > 0:
            masks = results[0].masks
            boxes = results[0].boxes

            # Find the largest mask (most prominent animal)
            largest_idx = 0
            largest_area = 0

            for i, mask in enumerate(masks):
                # Use .data attribute to get the mask tensor, squeeze to 2D
                mask_data = mask.data.cpu().numpy().squeeze()
                mask_binary = (mask_data > 0.5).astype(np.uint8)
                area = np.sum(mask_binary)

                if area > largest_area:
                    largest_area = area
                    largest_idx = i

            # Get the largest mask, squeeze to 2D
            mask_data = masks[largest_idx].data.cpu().numpy().squeeze()
            mask_resized = cv2.resize(mask_data.astype(np.uint8),
                                     (frame.shape[1], frame.shape[0]))
            animal_mask = (mask_resized > 0.5).astype(np.uint8)

            # Get bounding box
            if boxes is not None and len(boxes) > largest_idx:
                box = boxes[largest_idx]
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                conf = float(box.conf[0])

                # Draw bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Draw label
                label = f"Animal {conf:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 4),
                             (x1 + label_size[0], y1), (0, 255, 0), -1)
                cv2.putText(annotated_frame, label, (x1, y1 - 2),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # Overlay mask
            color_mask = np.zeros_like(frame)
            color_mask[:] = (0, 255, 0)  # Green
            color_mask = color_mask * animal_mask[:, :, np.newaxis]
            alpha = 0.3
            annotated_frame = cv2.addWeighted(annotated_frame, 1 - alpha,
                                             color_mask, alpha, 0)

        return annotated_frame, animal_mask

    def detect_motion(self, frame: np.ndarray, animal_mask: Optional[np.ndarray]) -> dict:
        """
        Detect motion within the animal region.

        Args:
            frame: Current frame (BGR format)
            animal_mask: Binary mask of the animal region

        Returns:
            Dictionary with motion metrics
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blurred = cv2.GaussianBlur(gray, (21, 21), 0)

        if self.prev_frame is None or animal_mask is None:
            self.prev_frame = gray_blurred
            self.prev_mask = animal_mask
            return {
                'motion_detected': False,
                'motion_area': 0,
                'motion_ratio': 0.0,
                'avg_motion': 0.0
            }

        # Compute frame difference
        frame_diff = cv2.absdiff(self.prev_frame, gray_blurred)

        # Apply animal mask to focus on motion within the animal region
        if animal_mask is not None:
            frame_diff_masked = cv2.bitwise_and(frame_diff, frame_diff, mask=animal_mask)
        else:
            frame_diff_masked = frame_diff

        # Threshold the difference
        _, thresh = cv2.threshold(frame_diff_masked, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)

        # Calculate motion metrics
        motion_area = np.sum(thresh > 0)
        avg_motion = np.mean(frame_diff_masked)

        # Calculate motion ratio within animal mask
        if animal_mask is not None:
            animal_area = np.sum(animal_mask > 0)
            motion_ratio = motion_area / animal_area if animal_area > 0 else 0.0
        else:
            motion_ratio = 0.0

        # Check if motion is significant
        motion_detected = motion_area > MIN_MOTION_AREA

        # Update previous frame
        self.prev_frame = gray_blurred
        self.prev_mask = animal_mask

        return {
            'motion_detected': motion_detected,
            'motion_area': motion_area,
            'motion_ratio': motion_ratio,
            'avg_motion': avg_motion,
            'motion_visualization': thresh
        }

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Process a frame to detect animal and motion.

        Args:
            frame: Input frame (BGR format)

        Returns:
            Tuple of (annotated frame, detection info)
        """
        # Detect animal
        annotated_frame, animal_mask = self.detect_animal(frame)

        # Detect motion
        motion_info = self.detect_motion(frame, animal_mask)

        # Determine if walking (animal present AND motion detected)
        animal_present = animal_mask is not None
        walking_detected = animal_present and motion_info['motion_detected']

        # Add motion visualization if available
        if 'motion_visualization' in motion_info and motion_info['motion_visualization'] is not None:
            # Show motion in red
            motion_vis = motion_info['motion_visualization']
            color_motion = np.zeros_like(frame)
            color_motion[:, :, 2] = motion_vis  # Red channel
            annotated_frame = cv2.addWeighted(annotated_frame, 1.0, color_motion, 0.5, 0)

        # Add status text
        if walking_detected:
            status_text = "WALKING DETECTED"
            status_color = (0, 255, 0)
        elif animal_present:
            status_text = "Animal Present (Not Walking)"
            status_color = (0, 165, 255)  # Orange
        else:
            status_text = "No Animal Detected"
            status_color = (0, 0, 255)  # Red

        cv2.putText(annotated_frame, status_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)

        # Add motion info
        motion_text = f"Motion Area: {motion_info['motion_area']:.0f} px"
        cv2.putText(annotated_frame, motion_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        motion_ratio_text = f"Motion Ratio: {motion_info['motion_ratio']:.2%}"
        cv2.putText(annotated_frame, motion_ratio_text, (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        info = {
            'walking_detected': walking_detected,
            'animal_present': animal_present,
            'motion_info': motion_info
        }

        return annotated_frame, info


def process_video(input_path: Path, output_path: Path, detector: AnimalMotionDetector,
                 show_preview: bool = True, max_frames: Optional[int] = None) -> dict:
    """
    Process a video file for animal walking detection.

    Args:
        input_path: Path to input video
        output_path: Path to output video
        detector: AnimalMotionDetector instance
        show_preview: Whether to show preview window
        max_frames: Maximum number of frames to process (None for all)

    Returns:
        Dictionary with processing statistics
    """
    # Open video
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {input_path}")

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Create output writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))

    # Statistics
    stats = {
        'total_frames': total_frames,
        'frames_processed': 0,
        'frames_with_animal': 0,
        'frames_with_walking': 0,
        'processing_time': 0.0
    }

    print(f"Processing video: {input_path}")
    print(f"Resolution: {frame_width}x{frame_height}")
    print(f"FPS: {fps}")
    print(f"Total frames: {total_frames}")

    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Process frame
        annotated_frame, info = detector.process_frame(frame)

        # Update statistics
        stats['frames_processed'] += 1
        if info['animal_present']:
            stats['frames_with_animal'] += 1
        if info['walking_detected']:
            stats['frames_with_walking'] += 1

        # Write output frame
        out.write(annotated_frame)

        # Show preview
        if show_preview:
            # Add frame info
            frame_info = f"Frame: {frame_count + 1}/{total_frames}"
            cv2.putText(annotated_frame, frame_info, (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow('Animal Walking Detection', annotated_frame)

            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_count += 1

        # Check max frames
        if max_frames and frame_count >= max_frames:
            break

        # Progress indicator
        if frame_count % 50 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})")

    # Calculate processing time
    stats['processing_time'] = time.time() - start_time

    # Release resources
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    return stats


def process_image(input_path: Path, output_path: Path, detector: AnimalMotionDetector,
                 show_preview: bool = True) -> dict:
    """
    Process a single image for animal walking detection.

    Args:
        input_path: Path to input image
        output_path: Path to output image
        detector: AnimalMotionDetector instance
        show_preview: Whether to show preview window

    Returns:
        Dictionary with processing statistics
    """
    # Read image
    frame = cv2.imread(str(input_path))
    if frame is None:
        raise ValueError(f"Could not load image: {input_path}")

    # Process frame
    start_time = time.time()
    annotated_frame, info = detector.process_frame(frame)
    processing_time = time.time() - start_time

    # Save output
    cv2.imwrite(str(output_path), annotated_frame)

    # Statistics
    stats = {
        'frames_processed': 1,
        'frames_with_animal': 1 if info['animal_present'] else 0,
        'frames_with_walking': 1 if info['walking_detected'] else 0,
        'processing_time': processing_time
    }

    print(f"Processed image: {input_path}")
    print(f"Animal present: {info['animal_present']}")
    print(f"Walking detected: {info['walking_detected']}")
    print(f"Processing time: {processing_time:.3f} seconds")

    # Show preview
    if show_preview:
        cv2.imshow('Animal Walking Detection', annotated_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return stats


def main():
    """Main function to run animal walking detection."""
    parser = argparse.ArgumentParser(
        description='Animal Motion Detection using YOLOE (no class specification needed)'
    )
    parser.add_argument('input', type=str, help='Input video or image file')
    parser.add_argument('--output', type=str, default=None, help='Output file path')
    parser.add_argument('--model', type=str, default=None, help='Path to YOLOE model')
    parser.add_argument('--conf', type=float, default=CONF_THRESHOLD, help='Confidence threshold')
    parser.add_argument('--max-frames', type=int, default=None, help='Maximum frames to process')
    parser.add_argument('--no-preview', action='store_true', help='Disable preview window')
    parser.add_argument('--image', action='store_true', help='Process as single image')

    args = parser.parse_args()

    # Determine input type
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return

    # Set output path
    if args.output:
        output_path = Path(args.output)
    else:
        # Default output path
        output_path = input_path.parent / f"{input_path.stem}_motion_detected{input_path.suffix}"

    # Set model path
    if args.model:
        model_path = Path(args.model)
    else:
        model_path = BORIS_AI_AGENT_DIR / "yoloe-26l-seg.pt"

    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        return

    # Initialize detector
    detector = AnimalMotionDetector(model_path, conf_threshold=args.conf)

    # Process based on file type
    if args.image or input_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
        print("Processing as image...")
        stats = process_image(input_path, output_path, detector, show_preview=not args.no_preview)
    else:
        print("Processing as video...")
        stats = process_video(input_path, output_path, detector,
                             show_preview=not args.no_preview, max_frames=args.max_frames)

    # Print statistics
    print("\n" + "="*50)
    print("Processing Statistics:")
    print("="*50)
    print(f"Frames processed: {stats['frames_processed']}")
    print(f"Frames with animal: {stats['frames_with_animal']}")
    print(f"Frames with walking: {stats['frames_with_walking']}")
    print(f"Processing time: {stats['processing_time']:.2f} seconds")
    print(f"Output saved to: {output_path}")

    if stats['frames_processed'] > 0:
        animal_ratio = (stats['frames_with_animal'] / stats['frames_processed']) * 100
        walking_ratio = (stats['frames_with_walking'] / stats['frames_processed']) * 100
        print(f"Animal presence: {animal_ratio:.1f}%")
        print(f"Walking ratio: {walking_ratio:.1f}%")


if __name__ == "__main__":
    main()
