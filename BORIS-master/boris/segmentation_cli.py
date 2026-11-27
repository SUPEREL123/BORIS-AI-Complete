"""
Command-line entry point for YOLOE segmentation.

Usage:
    python -m boris.segmentation_cli --video input.mp4 --output out.mp4 --classes panda person
    python -m boris.segmentation_cli --video-dir /path/to/videos --output-dir /path/to/output --classes dog cat

Inference runs in the isolated YOLOE environment, never in the BORIS process.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import config as cfg
from .segmentation import (
    DEFAULT_MODEL_PATH,
    build_job,
    inference_runtime,
    run_directory,
)

RUNNER_SCRIPT = str(Path(__file__).with_name("chat_segmentation_runner.py"))


def run_isolated(job: dict, quiet: bool = False) -> tuple[int, str, dict]:
    """
    Run one segmentation job in the isolated environment.

    Returns:
        tuple[int, str, dict]: (exit code, error message, result summary)
    """
    try:
        python, workdir = inference_runtime()
    except Exception as exc:  # noqa: BLE001
        return 1, str(exc), {}

    process = subprocess.Popen(
        [python, "-u", RUNNER_SCRIPT],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=workdir,
        text=True,
    )
    process.stdin.write(json.dumps(job) + "\n")
    process.stdin.close()

    result: dict = {}
    error = ""
    for line in process.stdout:
        if not line.startswith("BORIS_JOB "):
            continue
        try:
            data = json.loads(line[len("BORIS_JOB "):])
        except ValueError:
            continue
        if data.get("kind") == "progress" and not quiet:
            print(f"\r[{data.get('percent', 0):3d}%] {data.get('message', '')}", end="", flush=True)
        elif data.get("kind") == "result":
            result = data.get("result", {})
        elif data.get("kind") == "error":
            error = data.get("message", "")
    process.wait()
    if not quiet:
        print()
    if process.returncode != 0 and not error:
        error = (process.stderr.read() or "").strip()[-2000:] or "The segmentation process failed."
    return process.returncode, error, result


def segment_single(args) -> int:
    """Run segmentation on a single video. Returns exit code."""
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: video not found: {video_path}", file=sys.stderr)
        return 1

    model_path = Path(args.model) if args.model else DEFAULT_MODEL_PATH
    if args.model and not model_path.exists():
        print(f"Error: model not found: {model_path}", file=sys.stderr)
        return 1

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    if not classes:
        print("Error: at least one class is required", file=sys.stderr)
        return 1

    output_path = Path(args.output) if args.output else video_path.with_name(f"{video_path.stem}_segmented.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Video:   {video_path}")
    print(f"Output:  {output_path}")
    print(f"Model:   {model_path if model_path.exists() else 'yoloe-26s-seg.pt'}")
    print(f"Classes: {classes}")
    print(f"Conf:    {args.conf}")
    print()

    job = build_job(
        video_path,
        classes,
        conf=args.conf,
        model_path=str(model_path) if model_path.exists() else None,
        output_dir=run_directory(output_path.parent, output_path.stem),
    )
    code, error, result = run_isolated(job)
    if code != 0 or not result.get("output_video"):
        print(f"Failed: {error}", file=sys.stderr)
        return 1
    produced = Path(result["output_video"])
    shutil.move(str(produced), str(output_path))
    print(f"Done: {output_path}")
    return 0


def segment_batch(args) -> int:
    """Run segmentation on all videos in a directory. Returns exit code."""
    video_dir = Path(args.video_dir)
    if not video_dir.is_dir():
        print(f"Error: not a directory: {video_dir}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir) if args.output_dir else video_dir / cfg.YOLOE_OUTPUT_SUBDIR
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.model) if args.model else DEFAULT_MODEL_PATH
    if args.model and not model_path.exists():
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

    done = 0
    for index, video in enumerate(videos, start=1):
        out_path = output_dir / f"{video.stem}.mp4"
        print(f"--- {index}/{len(videos)}: {video.name}")
        job = build_job(
            video,
            classes,
            conf=args.conf,
            model_path=str(model_path) if model_path.exists() else None,
            output_dir=run_directory(output_dir, video.stem),
        )
        code, error, result = run_isolated(job)
        if code != 0 or not result.get("output_video"):
            print(f"Failed: {error}", file=sys.stderr)
            return 1
        shutil.move(result["output_video"], str(out_path))
        print(f"Done: {out_path}")
        done += 1
    print(f"All done. {done} video(s) segmented.")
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
    parser.add_argument("--format", default=".mp4", help="Output format extension (default: .mp4)")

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
