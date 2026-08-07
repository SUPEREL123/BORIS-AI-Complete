"""
Standalone YOLOE video segmentation script
Simply change the VIDEO_PATH variable below to run on your own video

Run from the project root directory:
    cd /Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)
    uv run --active --project boris python BORIS_ai_agent/run_yoloe_local.py
"""

from pathlib import Path
import sys

# Add the BORIS_ai_agent directory to the path so we can import ultralytics
BORIS_AI_AGENT_DIR = Path(__file__).resolve().parent
if str(BORIS_AI_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(BORIS_AI_AGENT_DIR))

from ultralytics import YOLOE

# ==================== CHANGE YOUR VIDEO PATH HERE ====================
VIDEO_PATH = "/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/BORIS_ai_agent/oceanpark_test.mp4"
# =====================================================================

# ==================== CHANGE YOUR DETECTION CLASS HERE ====================
# Common classes: person, car, dog, cat, bird, lion, tiger, elephant, etc.
# Or leave as "panda" if that's what you want to detect
DETECTION_CLASSES = ["animal", "human"]  # List of classes to detect
# =====================================================================

# Optional: Change model path if needed
MODEL_PATH = Path(__file__).resolve().parent / "yoloe-26l-seg.pt"

# Optional: Change output directory
OUTPUT_DIR = Path(__file__).resolve().parent / "segmented_video"


def run_yoloe_segmentation():
    """Run YOLOE segmentation on the specified video"""
    
    video_path = Path(VIDEO_PATH)
    model_path = Path(MODEL_PATH)
    output_dir = Path(OUTPUT_DIR)
    
    # Check if video file exists
    if not video_path.exists():
        print(f"❌ Error: Video file not found: {video_path}")
        print("Please update the VIDEO_PATH variable in this script with your video file path.")
        return
    
    # Check if model file exists
    if not model_path.exists():
        print(f"❌ Error: Model file not found: {model_path}")
        return
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"✅ Loading YOLOE model from: {model_path}")
    model = YOLOE(str(model_path))
    
    # Set detection classes
    if DETECTION_CLASSES:
        model.set_classes(DETECTION_CLASSES)
        print(f"✅ Detecting classes: {DETECTION_CLASSES}")
    
    print(f"✅ Processing video: {video_path}")
    print(f"✅ Output will be saved to: {output_dir}")
    
    # Run prediction
    results = model.predict(
        source=str(video_path),
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        save=True,
        conf=0.25,  # Confidence threshold (adjust as needed)
    )
    
    print(f"\n✅ Done! Saved annotated video under: {output_dir}")
    print(f"   Check the 'segmented_video' folder for your results.")
    
    # Show first result
    if results:
        results[0].show()


if __name__ == "__main__":
    run_yoloe_segmentation()