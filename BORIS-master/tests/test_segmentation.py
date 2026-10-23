"""
Tests for the YOLOE segmentation integration.

These tests focus on the parts that don't require the ultralytics package
or a real model file: path resolution, output naming, and the worker
class instantiation.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Make sure the boris package is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from boris.segmentation import SegmentationWorker, DEFAULT_MODEL_PATH


class TestSegmentationWorker:
    """Tests for SegmentationWorker that don't require ultralytics."""

    def test_default_model_path_exists_or_is_well_formed(self):
        """The default model path should point to a .pt file."""
        assert str(DEFAULT_MODEL_PATH).endswith(".pt")
        assert "yoloe" in str(DEFAULT_MODEL_PATH).lower()

    def test_worker_stores_parameters(self, tmp_path):
        """Worker should store all constructor parameters as attributes."""
        video = tmp_path / "input.mp4"
        video.write_bytes(b"fake video data")
        output = tmp_path / "out.avi"
        model = tmp_path / "model.pt"
        model.write_bytes(b"fake model")

        worker = SegmentationWorker(
            video_path=str(video),
            output_path=str(output),
            classes=["panda", "person"],
            model_path=str(model),
            conf=0.2,
        )

        assert worker.video_path == video
        assert worker.output_path == output
        assert worker.classes == ["panda", "person"]
        assert worker.model_path == model
        assert worker.conf == 0.2
        assert worker._cancelled is False

    def test_worker_cancel_sets_flag(self, tmp_path):
        """cancel() should set the internal cancellation flag."""
        video = tmp_path / "input.mp4"
        video.write_bytes(b"x")
        worker = SegmentationWorker(
            video_path=str(video),
            output_path=str(tmp_path / "out.avi"),
            classes=["panda"],
        )
        assert worker._cancelled is False
        worker.cancel()
        assert worker._cancelled is True

    def test_worker_fails_on_missing_video(self, tmp_path):
        """run() should emit failed() when the video file doesn't exist."""
        worker = SegmentationWorker(
            video_path=str(tmp_path / "nonexistent.mp4"),
            output_path=str(tmp_path / "out.avi"),
            classes=["panda"],
        )

        signals = []
        worker.failed.connect(lambda msg: signals.append(("failed", msg)))
        worker.finished.connect(lambda p: signals.append(("finished", p)))

        worker.run()

        assert len(signals) == 1
        assert signals[0][0] == "failed"
        assert "not found" in signals[0][1].lower()

    def test_worker_fails_on_missing_model(self, tmp_path):
        """run() should emit failed() when the model file doesn't exist."""
        video = tmp_path / "input.mp4"
        video.write_bytes(b"x")
        worker = SegmentationWorker(
            video_path=str(video),
            output_path=str(tmp_path / "out.avi"),
            classes=["panda"],
            model_path=str(tmp_path / "nonexistent.pt"),
        )

        signals = []
        worker.failed.connect(lambda msg: signals.append(("failed", msg)))

        worker.run()

        assert len(signals) == 1
        assert "model" in signals[0][1].lower()

    def test_resolve_output_path_finds_avi(self, tmp_path):
        """_resolve_output_path should find an .avi file in the output dir."""
        video = tmp_path / "input.mp4"
        video.write_bytes(b"x")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        avi_file = out_dir / "input.avi"
        avi_file.write_bytes(b"fake avi")

        worker = SegmentationWorker(
            video_path=str(video),
            output_path=str(out_dir / "input.avi"),
            classes=["panda"],
        )

        result = worker._resolve_output_path()
        assert result == avi_file

    def test_resolve_output_path_returns_none_when_empty(self, tmp_path):
        """_resolve_output_path should return None when no output exists."""
        video = tmp_path / "input.mp4"
        video.write_bytes(b"x")
        out_dir = tmp_path / "out"
        out_dir.mkdir()

        worker = SegmentationWorker(
            video_path=str(video),
            output_path=str(out_dir / "input.avi"),
            classes=["panda"],
        )

        result = worker._resolve_output_path()
        assert result is None

    def test_estimate_total_frames_returns_zero_on_error(self, tmp_path):
        """_estimate_total_frames should return 0 when ffprobe fails."""
        video = tmp_path / "input.mp4"
        video.write_bytes(b"x")
        worker = SegmentationWorker(
            video_path=str(video),
            output_path=str(tmp_path / "out.avi"),
            classes=["panda"],
        )

        # ffprobe will fail on a fake file, so we expect 0.
        result = worker._estimate_total_frames()
        assert result == 0


class TestSegmentationWorkerSignals:
    """Verify the worker exposes the expected Qt signals."""

    def test_has_progress_signal(self, tmp_path):
        from PySide6.QtCore import Signal

        worker = SegmentationWorker(
            video_path=str(tmp_path / "x.mp4"),
            output_path=str(tmp_path / "out.avi"),
            classes=["panda"],
        )
        assert hasattr(worker, "progress")

    def test_has_finished_signal(self, tmp_path):
        worker = SegmentationWorker(
            video_path=str(tmp_path / "x.mp4"),
            output_path=str(tmp_path / "out.avi"),
            classes=["panda"],
        )
        assert hasattr(worker, "finished")

    def test_has_failed_signal(self, tmp_path):
        worker = SegmentationWorker(
            video_path=str(tmp_path / "x.mp4"),
            output_path=str(tmp_path / "out.avi"),
            classes=["panda"],
        )
        assert hasattr(worker, "failed")


class TestBatchSegmentationController:
    """Tests for BatchSegmentationController."""

    def test_controller_stores_jobs(self, tmp_path):
        from boris.segmentation import BatchSegmentationController

        jobs = [
            {
                "video_path": str(tmp_path / "a.mp4"),
                "output_path": str(tmp_path / "a.avi"),
                "classes": ["panda"],
            },
            {
                "video_path": str(tmp_path / "b.mp4"),
                "output_path": str(tmp_path / "b.avi"),
                "classes": ["dog"],
            },
        ]
        controller = BatchSegmentationController(jobs)
        assert controller.jobs == jobs
        assert controller.results == []
        assert controller._cancelled is False

    def test_controller_cancel_sets_flag(self, tmp_path):
        from boris.segmentation import BatchSegmentationController

        controller = BatchSegmentationController([])
        assert controller._cancelled is False
        controller.cancel()
        assert controller._cancelled is True

    def test_controller_has_signals(self, tmp_path):
        from boris.segmentation import BatchSegmentationController

        controller = BatchSegmentationController([])
        assert hasattr(controller, "progress")
        assert hasattr(controller, "finished")
        assert hasattr(controller, "failed")
        assert hasattr(controller, "batch_progress")
