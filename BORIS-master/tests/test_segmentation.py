"""
Tests for the YOLOE segmentation integration.

These tests focus on the parts that don't require the ultralytics package
or a real model file: path resolution, output naming, and the worker
class instantiation. Uses only the standard library so it runs without pytest.
"""

import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from boris.segmentation import SegmentationWorker, DEFAULT_MODEL_PATH


# --- Test runner ---

_tests_run = 0
_tests_passed = 0
_tests_failed = 0


def _run_test(name, func):
    global _tests_run, _tests_passed, _tests_failed
    _tests_run += 1
    try:
        func()
        print(f"  PASS: {name}")
        _tests_passed += 1
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL: {name}: {exc}")
        traceback.print_exc()
        _tests_failed += 1


# --- Tests ---


def test_default_model_path_is_well_formed():
    """The default model path should point to a .pt file."""
    assert str(DEFAULT_MODEL_PATH).endswith(".pt"), \
        f"expected .pt extension, got {DEFAULT_MODEL_PATH}"
    assert "yoloe" in str(DEFAULT_MODEL_PATH).lower(), \
        f"expected 'yoloe' in path, got {DEFAULT_MODEL_PATH}"


def test_worker_stores_parameters():
    """Worker should store all constructor parameters as attributes."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "input.mp4"
        video.write_bytes(b"fake video data")
        output = Path(tmp) / "out.avi"
        model = Path(tmp) / "model.pt"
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


def test_worker_cancel_sets_flag():
    """cancel() should set the internal cancellation flag."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "input.mp4"
        video.write_bytes(b"x")
        worker = SegmentationWorker(
            video_path=str(video),
            output_path=str(Path(tmp) / "out.avi"),
            classes=["panda"],
        )
        assert worker._cancelled is False
        worker.cancel()
        assert worker._cancelled is True


def test_worker_fails_on_missing_video():
    """run() should emit failed() when the video file doesn't exist."""
    with tempfile.TemporaryDirectory() as tmp:
        worker = SegmentationWorker(
            video_path=str(Path(tmp) / "nonexistent.mp4"),
            output_path=str(Path(tmp) / "out.avi"),
            classes=["panda"],
        )

        signals = []
        worker.failed.connect(lambda msg: signals.append(("failed", msg)))
        worker.finished.connect(lambda p: signals.append(("finished", p)))

        worker.run()

        assert len(signals) == 1, f"expected 1 signal, got {len(signals)}"
        assert signals[0][0] == "failed"
        assert "not found" in signals[0][1].lower()


def test_worker_fails_on_missing_model():
    """run() should emit failed() when the model file doesn't exist."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "input.mp4"
        video.write_bytes(b"x")
        worker = SegmentationWorker(
            video_path=str(video),
            output_path=str(Path(tmp) / "out.avi"),
            classes=["panda"],
            model_path=str(Path(tmp) / "nonexistent.pt"),
        )

        signals = []
        worker.failed.connect(lambda msg: signals.append(("failed", msg)))

        worker.run()

        assert len(signals) == 1
        assert "model" in signals[0][1].lower()


def test_resolve_output_path_finds_avi():
    """_resolve_output_path should find an .avi file in the output dir."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "input.mp4"
        video.write_bytes(b"x")
        out_dir = Path(tmp) / "out"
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


def test_resolve_output_path_returns_none_when_empty():
    """_resolve_output_path should return None when no output exists."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "input.mp4"
        video.write_bytes(b"x")
        out_dir = Path(tmp) / "out"
        out_dir.mkdir()

        worker = SegmentationWorker(
            video_path=str(video),
            output_path=str(out_dir / "input.avi"),
            classes=["panda"],
        )

        result = worker._resolve_output_path()
        assert result is None


def test_estimate_total_frames_returns_zero_on_error():
    """_estimate_total_frames should return 0 when ffprobe fails."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "input.mp4"
        video.write_bytes(b"x")
        worker = SegmentationWorker(
            video_path=str(video),
            output_path=str(Path(tmp) / "out.avi"),
            classes=["panda"],
        )

        # ffprobe will fail on a fake file, so we expect 0.
        result = worker._estimate_total_frames()
        assert result == 0


def test_has_progress_signal():
    """Worker should expose a progress signal."""
    with tempfile.TemporaryDirectory() as tmp:
        worker = SegmentationWorker(
            video_path=str(Path(tmp) / "x.mp4"),
            output_path=str(Path(tmp) / "out.avi"),
            classes=["panda"],
        )
        assert hasattr(worker, "progress")


def test_has_finished_signal():
    """Worker should expose a finished signal."""
    with tempfile.TemporaryDirectory() as tmp:
        worker = SegmentationWorker(
            video_path=str(Path(tmp) / "x.mp4"),
            output_path=str(Path(tmp) / "out.avi"),
            classes=["panda"],
        )
        assert hasattr(worker, "finished")


def test_has_failed_signal():
    """Worker should expose a failed signal."""
    with tempfile.TemporaryDirectory() as tmp:
        worker = SegmentationWorker(
            video_path=str(Path(tmp) / "x.mp4"),
            output_path=str(Path(tmp) / "out.avi"),
            classes=["panda"],
        )
        assert hasattr(worker, "failed")


# --- Batch controller tests ---


def test_batch_controller_stores_jobs():
    """BatchSegmentationController should store its jobs list."""
    from boris.segmentation import BatchSegmentationController

    with tempfile.TemporaryDirectory() as tmp:
        jobs = [
            {
                "video_path": str(Path(tmp) / "a.mp4"),
                "output_path": str(Path(tmp) / "a.avi"),
                "classes": ["panda"],
            },
            {
                "video_path": str(Path(tmp) / "b.mp4"),
                "output_path": str(Path(tmp) / "b.avi"),
                "classes": ["dog"],
            },
        ]
        controller = BatchSegmentationController(jobs)
        assert controller.jobs == jobs
        assert controller.results == []
        assert controller._cancelled is False


def test_batch_controller_cancel_sets_flag():
    """BatchSegmentationController.cancel() should set the cancellation flag."""
    from boris.segmentation import BatchSegmentationController

    controller = BatchSegmentationController([])
    assert controller._cancelled is False
    controller.cancel()
    assert controller._cancelled is True


def test_batch_controller_has_signals():
    """BatchSegmentationController should expose all expected signals."""
    from boris.segmentation import BatchSegmentationController

    controller = BatchSegmentationController([])
    assert hasattr(controller, "progress")
    assert hasattr(controller, "finished")
    assert hasattr(controller, "failed")
    assert hasattr(controller, "batch_progress")


# --- File manager helper tests ---


def test_open_in_file_manager_nonexistent_path():
    """open_in_file_manager should return False for non-existent paths."""
    from boris.segmentation import open_in_file_manager

    with tempfile.TemporaryDirectory() as tmp:
        result = open_in_file_manager(Path(tmp) / "nonexistent")
        assert result is False


# --- Main ---

if __name__ == "__main__":
    print("Running segmentation tests...")
    _run_test("test_default_model_path_is_well_formed", test_default_model_path_is_well_formed)
    _run_test("test_worker_stores_parameters", test_worker_stores_parameters)
    _run_test("test_worker_cancel_sets_flag", test_worker_cancel_sets_flag)
    _run_test("test_worker_fails_on_missing_video", test_worker_fails_on_missing_video)
    _run_test("test_worker_fails_on_missing_model", test_worker_fails_on_missing_model)
    _run_test("test_resolve_output_path_finds_avi", test_resolve_output_path_finds_avi)
    _run_test("test_resolve_output_path_returns_none_when_empty", test_resolve_output_path_returns_none_when_empty)
    _run_test("test_estimate_total_frames_returns_zero_on_error", test_estimate_total_frames_returns_zero_on_error)
    _run_test("test_has_progress_signal", test_has_progress_signal)
    _run_test("test_has_finished_signal", test_has_finished_signal)
    _run_test("test_has_failed_signal", test_has_failed_signal)
    _run_test("test_batch_controller_stores_jobs", test_batch_controller_stores_jobs)
    _run_test("test_batch_controller_cancel_sets_flag", test_batch_controller_cancel_sets_flag)
    _run_test("test_batch_controller_has_signals", test_batch_controller_has_signals)
    _run_test("test_open_in_file_manager_nonexistent_path", test_open_in_file_manager_nonexistent_path)

    print(f"\n{_tests_passed}/{_tests_run} passed, {_tests_failed} failed")
    sys.exit(0 if _tests_failed == 0 else 1)
