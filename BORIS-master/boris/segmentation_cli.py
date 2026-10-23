"""
Command-line entry point for YOLOE segmentation.

Usage:
    python -m boris.segmentation_cli --video input.mp4 --output out.avi --classes panda person
    python -m boris.segmentation_cli --video-dir /path/to/videos --output-dir /path/to/output --classes dog cat

This is a thin wrapper around boris.segmentation that lets users run
segmentation without launching the BORIS GUI.
"""

import argparse
import sys
from pathlib import Path

from . import config as cfg
from .segmentation import (
    DEFAULT_MODEL_PATH,
    SegmentationWorker,
    BatchSegmentationController,
)


def segment_single(args) -> int:
    """Run segmentation on a single video. Returns exit code."""
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: video not found: {video_path}", file=sys.stderr)
        return 1

    output_path = Path(args.output) if args.output else video_path.with_name(f"{video_path.stem}_segmented.avi")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.model) if args.model else DEFAULT_MODEL_PATH
    if not model_path.exists():
        print(f"Error: model not found: {model_path}", file=sys.stderr)
        return 1

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    if not classes:
        print("Error: at least one class is required", file=sys.stderr)
        return 1

    print(f"Video:   {video_path}")
    print(f"Output:  {output_path}")
    print(f"Model:   {model_path}")
    print(f"Classes: {classes}")
    print(f"Conf:    {args.conf}")
    print()

    worker = SegmentationWorker(
        video_path=str(video_path),
        output_path=str(output_path),
        classes=classes,
        model_path=str(model_path),
        conf=args.conf,
    )

    result = {"code": 1, "path": None, "error": None}

    def on_progress(pct, msg):
        print(f"\r[{pct:3d}%] {msg}", end="", flush=True)

    def on_finished(out_path):
        print()
        print(f"Done: {out_path}")
        result["code"] = 0
        result["path"] = out_path

    def on_failed(msg):
        print()
        print(f"Failed: {msg}", file=sys.stderr)
        result["error"] = msg

    worker.progress.connect(on_progress)
    worker.finished.connect(on_finished)
    worker.failed.connect(on_failed)

    worker.run()
    return result["code"]


def segment_batch(args) -> int:
    """Run segmentation on all videos in a directory. Returns exit code."""
    video_dir = Path(args.video_dir)
    if not video_dir.is_dir():
        print(f"Error: not a directory: {video_dir}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir) if args.output_dir else video_dir / cfg.YOLOE_OUTPUT_SUBDIR
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.model) if args.model else DEFAULT_MODEL_PATH
    if not model_path.exists():
        print(f"Error: model not found: {model_path}", file=sys.stderr)
        return 1

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    if not classes:
        print("Error: at least one class is required", file=sys.stderr)
        return 1

    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"}
    videos = sorted(p for p in video_dir.iterdir() if p.suffix.lower() in video_extensions and p.is_file())

    if not videos:
        print(f"No videos found in {video_dir}", file=sys.stderr)
        return 1

    print(f"Found {len(videos)} video(s) in {video_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Classes: {classes}")
    print()

    jobs = []
    for video in videos:
        out_ext = args.format if args.format else ".avi"
        if not out_ext.startswith("."):
            out_ext = "." + out_ext
        out_path = output_dir / f"{video.stem}{out_ext}"
        jobs.append({
            "video_path": str(video),
            "output_path": str(out_path),
            "classes": classes,
            "model_path": str(model_path),
            "conf": args.conf,
        })

    controller = BatchSegmentationController(jobs)

    def on_progress(pct, msg):
        print(f"\r[{pct:3d}%] {msg}", end="", flush=True)

    def on_batch_progress(done, total):
        print(f"\n--- Batch progress: {done}/{total} ---")

    def on_finished(results):
        print()
        print(f"All done. {len(results)} video(s) segmented:")
        for r in results:
            print(f"  {r}")

    def on_failed(msg):
        print(f"\nBatch failed: {msg}", file=sys.stderr)

    controller.progress.connect(on_progress)
    controller.batch_progress.connect(on_batch_progress)
    controller.finished.connect(on_finished)
    controller.failed.connect(on_failed)

    controller.start()
    # Block until the controller's thread finishes.
    if controller._thread:
        controller._thread.wait()

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run YOLOE video segmentation from the command line.",
    )
    parser.add_argument("--video", help="Path to a single video file")
    parser.add_argument("--video-dir", help="Path to a directory of videos (batch mode)")
    parser.add_argument("--output", help="Output path for single-video mode")
    parser.add_argument("--output-dir", help="Output directory for batch mode")
    parser.add_argument("--model", help=f"Path to YOLOE model (default: {DEFAULT_MODEL_PATH})")
    parser.add_argument("--classes", required=True, help="Comma-separated class names (e.g. 'panda,person')")
    parser.add_argument("--conf", type=float, default=cfg.YOLOE_DEFAULT_CONFIDENCE, help="Confidence threshold")
    parser.add_argument("--format", default=".avi", help="Output format extension (default: .avi)")

    args = parser.parse_args(argv)

    if args.video and args.video_dir:
        print("Error: specify either --video or --video-dir, not both", file=sys.stderr)
        return 1
    if not args.video and not args.video_dir:
        print("Error: specify --video or --video-dir", file=sys.stderr)
        return 1

    if args.video:
        return segment_single(args)
    return segment_batch(args)


if __name__ == "__main__":
    sys.exit(main())
