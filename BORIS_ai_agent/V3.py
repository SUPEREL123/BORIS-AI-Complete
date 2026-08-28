#!/usr/bin/env python3
"""
V3: First-Frame Animal Detection + VLM Description

Pipeline:
1. Read ONLY the first frame of the video
2. Run YOLOE segmentation to detect any animal (no class specification)
3. Send the segmented frame to Qwen 3.8 Flash via OpenRouter for description

Output:
- Saves the annotated first frame as an image
- Prints the AI description
- Returns a JSON with all results
"""

import sys
import os
import json
import base64
from pathlib import Path
from typing import Optional, Dict

import cv2
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from ultralytics import YOLOE

# Load env
load_dotenv(Path(__file__).resolve().parent / ".env")

# Config
BORIS_AI_AGENT_DIR = Path(__file__).resolve().parent
MODEL_PATH = BORIS_AI_AGENT_DIR / "yoloe-26l-seg.pt"
OUTPUT_DIR = BORIS_AI_AGENT_DIR / "v3_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
QWEN_MODEL = "qwen/qwen3.8-flash"
CONF_THRESHOLD = 0.1


class V3FirstFrameAnalyzer:
    """Run YOLOE + VLM on the first frame of a video."""

    def __init__(self):
        print(f"Loading YOLOE model from {MODEL_PATH}...")
        self.model = YOLOE(str(MODEL_PATH))
        # Generic prompt - no specific class needed
        self.model.set_classes(["animal"])
        print(f"✓ YOLOE loaded (prompt: 'animal')")

        if not OPENROUTER_API_KEY:
            raise ValueError("OPENROUTER_API_KEY not found in .env file")
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=OPENROUTER_API_KEY,
        )
        print(f"✓ OpenRouter client ready (model: {QWEN_MODEL})")

    def read_first_frame(self, video_path: Path) -> Optional[np.ndarray]:
        """Read only the first frame of the video."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"❌ Failed to open video: {video_path}")
            return None

        ret, frame = cap.read()
        cap.release()

        if not ret:
            print(f"❌ Failed to read first frame")
            return None

        print(f"✓ Read first frame: {frame.shape}")
        return frame

    def detect_animal(self, frame: np.ndarray) -> Dict:
        """
        Run YOLOE on the first frame to detect animal + get segmentation mask.
        Returns dict with annotated frame, mask, and detection info.
        """
        print("Running YOLOE on first frame...")
        results = self.model.predict(frame, conf=CONF_THRESHOLD, verbose=False)

        info = {
            "animal_detected": False,
            "confidence": 0.0,
            "bbox": None,
            "area": 0,
            "mask": None,
            "annotated_frame": frame.copy(),
        }

        if not results or results[0].masks is None or len(results[0].masks) == 0:
            print("⚠️  No animal detected in first frame")
            return info

        masks = results[0].masks
        boxes = results[0].boxes

        # Find the largest mask
        largest_idx = 0
        largest_area = 0
        for i, mask in enumerate(masks):
            mask_data = mask.data.cpu().numpy().squeeze()
            mask_binary = (mask_data > 0.5).astype(np.uint8)
            area = np.sum(mask_binary)
            if area > largest_area:
                largest_area = area
                largest_idx = i

        # Get mask
        mask_data = masks[largest_idx].data.cpu().numpy().squeeze()
        mask_resized = cv2.resize(
            mask_data.astype(np.uint8),
            (frame.shape[1], frame.shape[0]),
        )
        animal_mask = (mask_resized > 0.5).astype(np.uint8)

        # Get bounding box & confidence
        if boxes is not None and len(boxes) > largest_idx:
            box = boxes[largest_idx]
            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
            conf = float(box.conf[0])

            info["animal_detected"] = True
            info["confidence"] = conf
            info["bbox"] = (x1, y1, x2, y2)
            info["area"] = largest_area
            info["mask"] = animal_mask

            # Draw bounding box
            annotated = frame.copy()
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
            label = f"Animal {conf:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(
                annotated,
                (x1, y1 - label_size[1] - 8),
                (x1 + label_size[0], y1),
                (0, 255, 0),
                -1,
            )
            cv2.putText(
                annotated, label, (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )

            # Overlay mask in green
            color_mask = np.zeros_like(frame)
            color_mask[:] = (0, 255, 0)
            color_mask = color_mask * animal_mask[:, :, np.newaxis]
            alpha = 0.35
            annotated = cv2.addWeighted(annotated, 1 - alpha, color_mask, alpha, 0)

            info["annotated_frame"] = annotated
            print(f"✓ Animal detected (conf={conf:.3f}, area={largest_area} px)")

        return info

    def describe_with_qwen(self, frame: np.ndarray, context: str = "") -> Dict:
        """Send the annotated frame to Qwen 3.8 Flash for description."""
        # Resize aggressively to avoid rate limits / timeouts
        h, w = frame.shape[:2]
        max_dim = 512  # Smaller = faster, more reliable
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            frame_resized = cv2.resize(frame, (new_w, new_h))
        else:
            frame_resized = frame

        # Encode
        _, buffer = cv2.imencode(".jpg", frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 80])
        frame_b64 = base64.b64encode(buffer.tobytes()).decode()

        prompt = (
            "Analyze this image and describe what you see in 1-2 concise sentences. "
            "Focus on: what animal is shown, what it's doing, its posture, and any notable details. "
            "Be specific and observational."
        )
        if context:
            prompt += f"\n\nContext: {context}"

        try:
            print(f"Sending frame to {QWEN_MODEL}...")
            response = self.client.chat.completions.create(
                model=QWEN_MODEL,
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
                "model": QWEN_MODEL,
                "tokens": tokens,
                "error": None,
            }
        except Exception as e:
            print(f"❌ Qwen API error: {e}")
            return {
                "description": f"[Error: {str(e)[:200]}]",
                "success": False,
                "model": QWEN_MODEL,
                "tokens": 0,
                "error": str(e),
            }

    def analyze_video(self, video_path: Path, context: str = "") -> Dict:
        """Full pipeline: read first frame → YOLOE → Qwen VLM."""
        print("=" * 60)
        print(f"🎬 V3 Analysis: {video_path.name}")
        print("=" * 60)

        if not video_path.exists():
            return {"error": f"Video not found: {video_path}"}

        # Step 1: Read first frame
        frame = self.read_first_frame(video_path)
        if frame is None:
            return {"error": "Failed to read first frame"}

        # Step 2: YOLOE detection
        detection = self.detect_animal(frame)

        # Save annotated frame
        annotated = detection["annotated_frame"]
        annotated_path = OUTPUT_DIR / f"{video_path.stem}_v3_annotated.jpg"
        cv2.imwrite(str(annotated_path), annotated)
        print(f"✓ Saved annotated frame: {annotated_path.name}")

        # Step 3: Qwen VLM description
        vlm_result = self.describe_with_qwen(annotated, context=context)

        # Build result
        result = {
            "video_name": video_path.name,
            "first_frame_shape": list(frame.shape),
            "yoloe_detection": {
                "animal_detected": detection["animal_detected"],
                "confidence": detection["confidence"],
                "bbox": detection["bbox"],
                "area_px": detection["area"],
            },
            "vlm_description": vlm_result,
            "annotated_frame_path": str(annotated_path),
        }

        # Save JSON
        json_path = OUTPUT_DIR / f"{video_path.stem}_v3_result.json"
        # Convert numpy types for JSON serialization
        result_json = json.loads(json.dumps(result, default=str))
        with open(json_path, "w") as f:
            json.dump(result_json, f, indent=2)
        print(f"✓ Saved JSON: {json_path.name}")

        # Print summary
        print()
        print("=" * 60)
        print("📊 RESULTS")
        print("=" * 60)
        print(f"Animal detected: {detection['animal_detected']}")
        if detection["animal_detected"]:
            print(f"Confidence:      {detection['confidence']:.3f}")
            print(f"BBox:            {detection['bbox']}")
            print(f"Area:            {detection['area']} pixels")
        print()
        print(f"🤖 VLM ({vlm_result['model']}):")
        print(f"   {vlm_result['description']}")
        print(f"   Tokens used: {vlm_result['tokens']}")
        print("=" * 60)

        return result


def main():
    """CLI entry point."""
    if len(sys.argv) < 2:
        print("Usage: python V3.py <video_path> [context]")
        print()
        print("Example:")
        print("  python V3.py lion1.mp4")
        print("  python V3.py panda.mp4 'a panda eating bamboo'")
        sys.exit(1)

    video_path = Path(sys.argv[1])
    context = sys.argv[2] if len(sys.argv) > 2 else ""

    analyzer = V3FirstFrameAnalyzer()
    result = analyzer.analyze_video(video_path, context=context)

    if "error" in result:
        print(f"\n❌ {result['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
