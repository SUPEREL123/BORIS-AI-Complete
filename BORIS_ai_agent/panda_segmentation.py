import argparse
from pathlib import Path

from ultralytics import YOLOE

VIDEO_PATH = Path("/paste/your/video/path.mp4")


def run_segmentation(video_path: str | Path, output_dir: str | Path, model_path: str | Path, classes: list[str] | None = None):
    root = Path(__file__).resolve().parent
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    model_path = Path(model_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLOE(str(model_path))
    model.set_classes(classes or ["panda"])

    results = model.predict(
        source=str(video_path),
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        save=True,
        conf=0.1,
    )

    results[0].show()
    print(f"Saved annotated video output under: {output_dir}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Run panda segmentation on a video file")
    parser.add_argument("--video", default=str(VIDEO_PATH), help="Path to the input video")
    parser.add_argument("--output-dir", help="Directory to store the segmented output")
    parser.add_argument("--model", default=str(Path(__file__).resolve().parent / "yoloe-26l-seg.pt"), help="Path to the YOLOE model")
    parser.add_argument("--classes", nargs="*", default=["panda"], help="Class names to detect")
    args = parser.parse_args()

    video_path = Path(args.video).expanduser()
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else video_path.parent / "segmented_video"
    run_segmentation(video_path, output_dir, args.model, args.classes)


if __name__ == "__main__":
    main()
