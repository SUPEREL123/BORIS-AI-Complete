"""
YOLOE video segmentation for BORIS.

Inference never runs inside the GUI process: the heavy ML stack (torch,
ultralytics) is executed by a separate interpreter through
``chat_segmentation_runner``. A crash or a native failure in the ML stack can
therefore no longer take the BORIS window down with it.
"""

import logging
import subprocess
import sys
import uuid
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from . import config as cfg

logger = logging.getLogger(__name__)

# Default model path: the yoloe-26l-seg.pt that ships with the project.
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "BORIS_ai_agent"
    / cfg.YOLOE_DEFAULT_MODEL_FILENAME
)

DEFAULT_REMOTE_MODEL = "yoloe-26s-seg.pt"


def open_in_file_manager(path: str | Path) -> bool:
    """
    Open the given path in the system file manager.

    On macOS, opens the path with `open` (Finder).
    On Linux, uses `xdg-open`.
    On Windows, uses `os.startfile`.

    Returns True if the command was launched successfully.
    """
    path = Path(path)
    if not path.exists():
        logger.warning(f"Cannot open non-existent path: {path}")
        return False

    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif sys.platform.startswith("linux"):
            subprocess.Popen(["xdg-open", str(path)])
        elif sys.platform.startswith("win"):
            subprocess.Popen(["os.startfile", str(path)])
        else:
            logger.warning(f"Unsupported platform for open_in_file_manager: {sys.platform}")
            return False
        return True
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Failed to open {path} in file manager: {exc}")
        return False


def inference_runtime() -> tuple[str, str]:
    """
    Return (python executable, working directory) of the isolated runtime.

    The working directory holds the YOLOE text encoder and model cache.
    """
    from .chat_segmentation import inference_runtime as runtime

    return runtime()


def check_inference_runtime() -> tuple[bool, str]:
    """
    Check that the isolated interpreter can import the ML stack.

    The check runs in a separate process so the GUI process never imports
    torch or ultralytics.

    Returns:
        tuple[bool, str]: (ok, error message)
    """
    try:
        python, _ = inference_runtime()
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
    try:
        completed = subprocess.run(
            [python, "-c", "import ultralytics, cv2, torch"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"Could not run the inference environment: {exc}"
    if completed.returncode != 0:
        return False, (
            "The YOLOE inference environment is incomplete.\n\n"
            f"Interpreter: {python}\n\n"
            "Install the inference dependencies in that environment:\n"
            "    uv pip install --python <interpreter> 'ultralytics>=8.4.0' pip 'lap>=0.5.12' scipy"
        )
    return True, ""


def build_job(
    video_path: str | Path,
    classes: list[str],
    conf: float | None = None,
    model_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """
    Build a job for the isolated segmentation runner.

    Args:
        video_path: local video file to segment
        classes: object prompts for YOLOE
        conf: detection confidence
        model_path: YOLOE model file (absolute path or ultralytics model name)
        output_dir: fresh directory for the run outputs
    """
    prompts = [str(c).strip() for c in classes if str(c).strip()]
    if not prompts:
        raise ValueError("Choose at least one animal class to detect.")
    if model_path:
        model = str(model_path)
    elif DEFAULT_MODEL_PATH.is_file():
        model = str(DEFAULT_MODEL_PATH)
    else:
        model = DEFAULT_REMOTE_MODEL
    return {
        "video_path": str(Path(video_path).expanduser().resolve()),
        "prompts": prompts,
        "confidence": conf if conf is not None else cfg.YOLOE_DEFAULT_CONFIDENCE,
        "start_seconds": 0,
        "max_seconds": 0,
        "track": True,
        "output_fps": 15,
        "model_path": model,
        "output_dir": str(output_dir) if output_dir else "",
    }


def run_directory(project_dir: str | Path, name: str) -> Path:
    """Fresh output directory for one segmentation run."""
    safe = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in name)
    return Path(project_dir) / cfg.YOLOE_OUTPUT_SUBDIR / f"{safe}_{uuid.uuid4().hex[:6]}"


def estimate_total_frames(video_path: str | Path) -> int:
    """Best-effort frame count using ffprobe; 0 when unknown."""
    try:
        import json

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
            str(video_path),
        ]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        data = json.loads(out.stdout or "{}")
        stream = (data.get("streams") or [{}])[0]
        if "nb_read_frames" in stream:
            return int(stream["nb_read_frames"])
        duration = float(stream.get("duration", 0) or 0)
        rate = stream.get("r_frame_rate", "0/1")
        num, den = rate.split("/")
        fps = float(num) / float(den) if float(den) else 0.0
        return int(duration * fps)
    except Exception:  # noqa: BLE001
        return 0


class SegmentationController(QObject):
    """
    Runs one segmentation job in the isolated runtime.

    Signals:
        progress(int, str): percentage and message
        finished_result(str): absolute path of the produced video
        failed(str): error message
    """

    progress = Signal(int, str)
    finished_result = Signal(str)
    failed = Signal(str)

    def __init__(self, job: dict, parent=None):
        super().__init__(parent)
        self.job = job
        self.result: dict = {}
        self._process = None

    def start(self):
        from .chat_segmentation import SegmentationProcess

        ok, message = check_inference_runtime()
        if not ok:
            self.failed.emit(message)
            return
        self._process = SegmentationProcess(
            self.job,
            self.progress.emit,
            self._done,
            self.failed.emit,
            self,
        )
        self._process.launch()

    def _done(self, result: dict):
        video = result.get("output_video")
        if not video or not Path(video).is_file():
            self.failed.emit("Segmentation finished without a playable output file.")
            return
        self.result = result
        self.finished_result.emit(str(video))

    def cancel(self):
        if self._process is not None:
            self._process.cancel()


class BatchSegmentationController(QObject):
    """
    Runs several segmentation jobs one after the other in the isolated runtime.

    Signals:
        progress(int, str): percentage and message of the current job
        finished(list): list of produced video paths
        failed(str): error message of the first failure
        batch_progress(int, int): (done, total)
    """

    progress = Signal(int, str)
    finished = Signal(list)
    failed = Signal(str)
    batch_progress = Signal(int, int)

    def __init__(self, jobs: list[dict], parent=None):
        """
        Args:
            jobs: list of dicts with keys video_path, output_path, classes,
                  model_path (optional), conf (optional).
        """
        super().__init__(parent)
        self.jobs = jobs
        self.results: list[str] = []
        self._cancelled = False
        self._current = None

    def cancel(self):
        self._cancelled = True
        if self._current is not None:
            self._current.cancel()

    def start(self):
        self._run_next(0)

    def _run_next(self, index: int):
        if self._cancelled:
            self.failed.emit("Batch cancelled by user.")
            return
        if index >= len(self.jobs):
            self.batch_progress.emit(len(self.jobs), len(self.jobs))
            self.finished.emit(self.results)
            return
        job = self.jobs[index]
        self.batch_progress.emit(index, len(self.jobs))
        self.progress.emit(0, f"Job {index + 1}/{len(self.jobs)}: {Path(job['video_path']).name}")
        output_path = Path(job["output_path"])
        runner_job = build_job(
            job["video_path"],
            job.get("classes", []),
            conf=job.get("conf", cfg.YOLOE_DEFAULT_CONFIDENCE),
            model_path=job.get("model_path"),
            output_dir=run_directory(output_path.parent, output_path.stem),
        )
        controller = SegmentationController(runner_job, self)
        self._current = controller

        def on_done(video_path: str):
            final = output_path.with_suffix(".mp4")
            try:
                Path(video_path).replace(final)
            except OSError as exc:
                self.failed.emit(f"Could not store the segmentation output: {exc}")
                return
            self.results.append(str(final))
            self._run_next(index + 1)

        def on_failed(message: str):
            self.failed.emit(message)

        controller.finished_result.connect(on_done)
        controller.failed.connect(on_failed)
        controller.start()
