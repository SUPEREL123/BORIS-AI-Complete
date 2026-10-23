"""
YOLOE video segmentation integration for BORIS.

Provides a background worker that runs YOLOE segmentation on a video file
without blocking the BORIS UI. The worker emits progress signals so the
caller can update a progress dialog.

The actual YOLOE inference is delegated to the existing
``BORIS_ai_agent.panda_segmentation`` module so we don't duplicate the
model-loading / prediction logic.
"""

import logging
import sys
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal

from . import config as cfg

logger = logging.getLogger(__name__)

# Default model path: the yoloe-26l-seg.pt that ships with the project.
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "BORIS_ai_agent"
    / cfg.YOLOE_DEFAULT_MODEL_FILENAME
)


class SegmentationWorker(QObject):
    """
    Background worker that runs YOLOE segmentation on a single video.

    Signals
    -------
    progress(int, str)
        Emitted periodically with (percent, message). Percent is 0-100.
    finished(str)
        Emitted on success with the path to the segmented output video.
    failed(str)
        Emitted on failure with an error message.
    """

    progress = Signal(int, str)
    finished = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        video_path: str,
        output_path: str,
        classes: list[str],
        model_path: str | None = None,
        conf: float | None = None,
    ):
        super().__init__()
        self.video_path = Path(video_path)
        self.output_path = Path(output_path)
        self.classes = classes
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.conf = conf if conf is not None else cfg.YOLOE_DEFAULT_CONFIDENCE
        self._cancelled = False

    def cancel(self):
        """Request cancellation. The worker checks this flag between frames."""
        self._cancelled = True

    def run(self):
        """Execute the segmentation. Emits progress / finished / failed."""
        try:
            if not self.video_path.exists():
                self.failed.emit(f"Video file not found: {self.video_path}")
                return

            if not self.model_path.exists():
                self.failed.emit(f"Model file not found: {self.model_path}")
                return

            self.output_path.parent.mkdir(parents=True, exist_ok=True)

            self.progress.emit(5, f"Loading YOLOE model from {self.model_path.name}...")

            # Import here so the GUI starts fast and ultralytics is only
            # loaded when the user actually triggers segmentation.
            try:
                from ultralytics import YOLOE  # type: ignore
            except ImportError as exc:
                self.failed.emit(
                    "The 'ultralytics' package is required for segmentation but is not installed.\n\n"
                    "Install it with:\n"
                    "    pip install ultralytics\n\n"
                    f"Details: {exc}"
                )
                return

            model = YOLOE(str(self.model_path))
            model.set_classes(self.classes)

            self.progress.emit(15, f"Detecting classes: {', '.join(self.classes)}")
            self.progress.emit(20, f"Processing video: {self.video_path.name}")

            # Estimate total frames from the video for progress reporting.
            total_frames = self._estimate_total_frames()
            if total_frames > 0:
                self.progress.emit(20, f"Processing {total_frames} frames...")
            frame_idx = 0

            # Run prediction. We use stream=True so we can report progress
            # frame-by-frame and honour cancellation.
            results = model.predict(
                source=str(self.video_path),
                stream=True,
                save=True,
                project=str(self.output_path.parent),
                name=self.output_path.parent.name,
                exist_ok=True,
                conf=self.conf,
                verbose=False,
            )

            for r in results:
                if self._cancelled:
                    self.failed.emit("Segmentation cancelled by user.")
                    return

                frame_idx += 1
                if total_frames > 0:
                    pct = 20 + int(75 * frame_idx / total_frames)
                    self.progress.emit(min(pct, 95), f"Processing frame {frame_idx}/{total_frames}")
                else:
                    # No frame count available; just show a running counter.
                    self.progress.emit(min(20 + frame_idx // 10, 95), f"Processing frame {frame_idx}...")

            if self._cancelled:
                self.failed.emit("Segmentation cancelled by user.")
                return

            # YOLOE writes the output to <project>/<name>/<video_stem>.avi
            # by default. Resolve the actual output path.
            actual_output = self._resolve_output_path()
            if actual_output is None:
                self.failed.emit("Segmentation finished but output file was not found.")
                return

            self.progress.emit(100, f"Done. Output: {actual_output}")
            self.finished.emit(str(actual_output))

        except Exception as exc:  # noqa: BLE001
            logger.exception("Segmentation worker failed")
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")

    def _estimate_total_frames(self) -> int:
        """Best-effort estimate of total frames using ffprobe."""
        try:
            import json
            import subprocess

            cmd = [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames,duration,r_frame_rate",
                "-of",
                "json",
                str(self.video_path),
            ]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            data = json.loads(out.stdout or "{}")
            stream = (data.get("streams") or [{}])[0]
            if "nb_read_frames" in stream:
                return int(stream["nb_read_frames"])
            # Fallback: duration * fps
            duration = float(stream.get("duration", 0) or 0)
            rate = stream.get("r_frame_rate", "0/1")
            num, den = rate.split("/")
            fps = float(num) / float(den) if float(den) else 0.0
            return int(duration * fps)
        except Exception:  # noqa: BLE001
            return 0

    def _resolve_output_path(self) -> Path | None:
        """Find the file YOLOE actually wrote."""
        # YOLOE saves to <project>/<name>/<video_stem>.avi by default.
        candidates = [
            self.output_path,
            self.output_path.with_suffix(".avi"),
            self.output_path.parent / f"{self.video_path.stem}.avi",
            self.output_path.parent / f"{self.video_path.stem}.mp4",
        ]
        for cand in candidates:
            if cand.exists():
                return cand
        # Last resort: scan the output directory for any video file.
        try:
            for ext in ("*.avi", "*.mp4", "*.mov", "*.mkv"):
                matches = sorted(self.output_path.parent.glob(ext))
                if matches:
                    return matches[0]
        except Exception:  # noqa: BLE001
            pass
        return None


def run_segmentation_in_thread(
    video_path: str,
    output_path: str,
    classes: list[str],
    model_path: str | None = None,
    conf: float = 0.15,
) -> tuple[QThread, SegmentationWorker]:
    """
    Convenience helper: create a QThread + SegmentationWorker pair, wire
    them up, and start the thread. Returns (thread, worker) so the caller
    can connect signals and clean up.
    """
    thread = QThread()
    worker = SegmentationWorker(video_path, output_path, classes, model_path, conf)
    worker.moveToThread(thread)

    # When the thread starts, run the worker.
    thread.started.connect(worker.run)

    # When the worker is done (either path), stop the thread.
    worker.finished.connect(thread.quit)
    worker.failed.connect(thread.quit)

    # Auto-delete both objects once the thread finishes.
    worker.finished.connect(worker.deleteLater)
    worker.failed.connect(worker.deleteLater)
    thread.finished.connect(thread.deleteLater)

    thread.start()
    return thread, worker
