#!/usr/bin/env python3
"""
V4: Full-Video 1fps Pipeline (YOLOE + Qwen VLM)

Pipeline:
1. Read video at 1 frame per second
2. Run YOLOE on each sampled frame
3. Send annotated frame to Qwen 3.8 Flash for description
4. Save annotated video + JSON results

Usage:
    python V4.py <video_path> [optional_context]
    python V4.py lion1.mp4 "a lion in the wild"
"""

import sys
import os
import json
import base64
import time
from pathlib import Path
from typing import Dict, List, Optional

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
OUTPUT_DIR = BORIS_AI_AGENT_DIR / "v4_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
QWEN_MODEL = "mistralai/mistral-small-3.2-24b-instruct"
CONF_THRESHOLD = 0.1
FPS_TARGET = 1  # 1 frame per second

# Pricing in USD per 1M tokens (Mistral Small 3.2 24B on OpenRouter)
PRICE_INPUT_PER_M = 0.35   # $0.35 per 1M input tokens
PRICE_OUTPUT_PER_M = 2.75  # $2.75 per 1M output tokens


def calculate_price(input_tokens: int, output_tokens: int) -> dict:
    """Calculate cost in USD given input/output token counts."""
    input_cost = (input_tokens / 1_000_000) * PRICE_INPUT_PER_M
    output_cost = (output_tokens / 1_000_000) * PRICE_OUTPUT_PER_M
    total_cost = input_cost + output_cost
    return {
        "input_cost": round(input_cost, 6),
        "output_cost": round(output_cost, 6),
        "total_cost": round(total_cost, 6),
    }


class V4FullVideoAnalyzer:
    """Run YOLOE + VLM on every Nth frame (1 fps) of a video."""

    def __init__(self):
        print(f"Loading YOLOE model from {MODEL_PATH}...")
        self.model = YOLOE(str(MODEL_PATH))
        self.model.set_classes(["animal"])
        print(f"✓ YOLOE loaded (prompt: 'animal')")

        if not OPENROUTER_API_KEY:
            raise ValueError("OPENROUTER_API_KEY not found in .env file")
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=OPENROUTER_API_KEY,
        )
        print(f"✓ OpenRouter ready (model: {QWEN_MODEL})")

    def sample_frames_at_fps(self, video_path: Path, target_fps: float = 1.0) -> tuple:
        """
        Sample frames at target_fps from video.
        Returns (frames, frame_indices, timestamps, fps, total_frames).
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / video_fps if video_fps > 0 else 0

        # Calculate frame interval to achieve target fps
        frame_interval = max(1, int(round(video_fps / target_fps)))

        print(f"📹 Video info:")
        print(f"   Resolution: {width}x{height}")
        print(f"   FPS: {video_fps:.2f}")
        print(f"   Total frames: {total_frames}")
        print(f"   Duration: {duration:.2f}s")
        print(f"   Sampling every {frame_interval} frames → {target_fps} fps")

        frames = []
        indices = []
        timestamps = []

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                time_sec = frame_count / video_fps
                frames.append(frame)
                indices.append(frame_count)
                timestamps.append(time_sec)

            frame_count += 1

        cap.release()

        print(f"✓ Sampled {len(frames)} frames at ~{target_fps} fps")
        return frames, indices, timestamps, video_fps, total_frames

    def detect_animal(self, frame: np.ndarray) -> Dict:
        """Run YOLOE on a single frame."""
        results = self.model.predict(frame, conf=CONF_THRESHOLD, verbose=False)

        info = {
            "animal_detected": False,
            "confidence": 0.0,
            "bbox": None,
            "area": 0,
            "annotated_frame": frame.copy(),
        }

        if not results or results[0].masks is None or len(results[0].masks) == 0:
            return info

        masks = results[0].masks
        boxes = results[0].boxes

        # Find largest mask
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

        if boxes is not None and len(boxes) > largest_idx:
            box = boxes[largest_idx]
            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
            conf = float(box.conf[0])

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

            # Overlay mask
            color_mask = np.zeros_like(frame)
            color_mask[:] = (0, 255, 0)
            color_mask = color_mask * animal_mask[:, :, np.newaxis]
            alpha = 0.35
            annotated = cv2.addWeighted(annotated, 1 - alpha, color_mask, alpha, 0)

            info["animal_detected"] = True
            info["confidence"] = conf
            info["bbox"] = (x1, y1, x2, y2)
            info["area"] = largest_area
            info["annotated_frame"] = annotated

        return info

    def describe_with_qwen(self, frame: np.ndarray, context: str = "") -> Dict:
        """Send frame to Qwen 3.8 Flash for description."""
        # Resize to 512px for reliability
        h, w = frame.shape[:2]
        max_dim = 512
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            frame_resized = cv2.resize(frame, (new_w, new_h))
        else:
            frame_resized = frame

        _, buffer = cv2.imencode(".jpg", frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 70])
        frame_b64 = base64.b64encode(buffer.tobytes()).decode()

        prompt = (
            "What animal and what action? "
            "Answer in this format: [animal] [action]. "
            "Use simple words. No adjectives. Example: 'lion walking'"
        )
        if context:
            prompt += f"\n\nContext: {context}"

        try:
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
                max_tokens=100,
                temperature=0.7,
                timeout=60,
            )
            content = response.choices[0].message.content
            description = (content or "").strip()

            # Capture input/output token breakdown
            input_tokens = response.usage.prompt_tokens if response.usage else 0
            output_tokens = response.usage.completion_tokens if response.usage else 0
            total_tokens = response.usage.total_tokens if response.usage else 0

            return {
                "description": description,
                "success": bool(description),
                "model": QWEN_MODEL,
                "tokens": total_tokens,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "error": None,
            }
        except Exception as e:
            return {
                "description": f"[Error: {str(e)[:200]}]",
                "success": False,
                "model": QWEN_MODEL,
                "tokens": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "error": str(e),
            }

    def analyze_video(self, video_path: Path, context: str = "", target_fps: float = FPS_TARGET):
        """Full pipeline: sample at 1fps → YOLOE → Qwen for each frame."""
        print("=" * 60)
        print(f"🎬 V4 Analysis: {video_path.name}")
        print("=" * 60)

        if not video_path.exists():
            return {"error": f"Video not found: {video_path}"}

        # Step 1: Sample frames at target fps
        frames, indices, timestamps, video_fps, total_frames = self.sample_frames_at_fps(
            video_path, target_fps
        )

        if not frames:
            return {"error": "No frames sampled"}

        # Step 2 & 3: YOLOE + Qwen on each frame
        results = []
        total_tokens = 0
        total_input_tokens = 0
        total_output_tokens = 0
        start_time = time.time()

        for i, (frame, frame_idx, time_sec) in enumerate(zip(frames, indices, timestamps)):
            minutes = int(time_sec // 60)
            seconds = time_sec % 60
            time_str = f"{minutes:02d}:{seconds:05.2f}"

            print(f"\n[{i+1}/{len(frames)}] Frame {frame_idx} at {time_str}")

            # YOLOE
            detection = self.detect_animal(frame)
            annotated = detection["annotated_frame"]
            det_status = "✓ animal" if detection["animal_detected"] else "✗ none"
            print(f"  YOLOE: {det_status} (conf={detection['confidence']:.3f})")

            # Save annotated frame
            frame_path = OUTPUT_DIR / f"{video_path.stem}_v4_frame{i:03d}_{time_str.replace(':', '_')}.jpg"
            cv2.imwrite(str(frame_path), annotated)

            # Qwen VLM
            vlm = self.describe_with_qwen(annotated, context=context)
            total_tokens += vlm.get("tokens", 0)
            total_input_tokens += vlm.get("input_tokens", 0)
            total_output_tokens += vlm.get("output_tokens", 0)
            if vlm["success"]:
                in_t = vlm.get("input_tokens", 0)
                out_t = vlm.get("output_tokens", 0)
                print(f"  Qwen: {vlm['description'][:80]}... [in:{in_t} out:{out_t}]")
            else:
                err_msg = vlm.get("error") or "unknown"
                print(f"  Qwen: ❌ {str(err_msg)[:80]}")

            results.append({
                "frame_index": frame_idx,
                "time_sec": round(time_sec, 3),
                "time_str": time_str,
                "yoloe": {
                    "animal_detected": detection["animal_detected"],
                    "confidence": detection["confidence"],
                    "bbox": detection["bbox"],
                    "area_px": detection["area"],
                },
                "vlm": vlm,
                "annotated_frame": str(frame_path),
            })

            # Pause between frames to avoid rate limits
            if i < len(frames) - 1:
                pause = 10  # seconds
                print(f"  ⏸️  Pausing {pause}s...")
                time.sleep(pause)

        elapsed = time.time() - start_time

        # Calculate prices for each frame
        for r in results:
            in_t = r["vlm"].get("input_tokens", 0)
            out_t = r["vlm"].get("output_tokens", 0)
            r["vlm"]["price"] = calculate_price(in_t, out_t)

        # Calculate total prices
        total_price = calculate_price(total_input_tokens, total_output_tokens)

        # Save summary
        successful = sum(1 for r in results if r["vlm"]["success"])
        detected = sum(1 for r in results if r["yoloe"]["animal_detected"])
        summary = {
            "video_name": video_path.name,
            "video_fps": video_fps,
            "total_frames": total_frames,
            "target_fps": target_fps,
            "frames_sampled": len(frames),
            "frames_with_animal": detected,
            "frames_described_successfully": successful,
            "total_tokens": total_tokens,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_price": total_price,
            "price_input_per_m": PRICE_INPUT_PER_M,
            "price_output_per_m": PRICE_OUTPUT_PER_M,
            "elapsed_seconds": round(elapsed, 2),
            "context": context,
            "results": results,
        }

        json_path = OUTPUT_DIR / f"{video_path.stem}_v4_result.json"
        # Convert any non-serializable values
        summary_json = json.loads(json.dumps(summary, default=str))
        with open(json_path, "w") as f:
            json.dump(summary_json, f, indent=2)
        print(f"\n✓ Saved results: {json_path.name}")

        # Print summary
        print()
        print("=" * 60)
        print("📊 V4 SUMMARY")
        print("=" * 60)
        print(f"Frames sampled (at {target_fps} fps):  {len(frames)}")
        print(f"Frames with animal detected:    {detected}")
        print(f"Frames described successfully:  {successful}")
        print(f"Total tokens:                    {total_tokens} (in:{total_input_tokens} + out:{total_output_tokens})")
        print(f"Total cost:                      ${total_price['total_cost']:.4f} (in:${total_price['input_cost']:.4f} + out:${total_price['output_cost']:.4f})")
        print(f"Total time:                     {elapsed:.1f}s")
        print(f"Avg time per frame:             {elapsed/len(frames):.1f}s")
        print("=" * 60)

        return summary


def main():
    if len(sys.argv) < 2:
        print("Usage: python V4.py <video_path> [context] [fps]")
        print()
        print("Examples:")
        print("  python V4.py lion1.mp4")
        print("  python V4.py lion1.mp4 'a lion walking in the wild'")
        print("  python V4.py lion1.mp4 'lions' 0.5  # 0.5 fps")
        sys.exit(1)

    video_path = Path(sys.argv[1])
    context = sys.argv[2] if len(sys.argv) > 2 else ""
    fps = float(sys.argv[3]) if len(sys.argv) > 3 else FPS_TARGET

    analyzer = V4FullVideoAnalyzer()
    result = analyzer.analyze_video(video_path, context=context, target_fps=fps)

    if "error" in result:
        print(f"\n❌ {result['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
