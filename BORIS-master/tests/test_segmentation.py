"""
Tests for the YOLOE segmentation integration.

These tests focus on the parts that don't require the ultralytics package
or a real model file: job building, path resolution and the controller API.
They also assert that the GUI process never imports the ML stack.
"""

import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from boris.segmentation import (
    BatchSegmentationController,
    DEFAULT_MODEL_PATH,
    SegmentationController,
    build_job,
    estimate_total_frames,
    open_in_file_manager,
    run_directory,
)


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


def test_build_job_requires_prompts():
    """build_job should reject an empty class list."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "input.mp4"
        video.write_bytes(b"x")
        try:
            build_job(str(video), [])
        except ValueError:
            return
        raise AssertionError("expected a ValueError for an empty prompt list")


def test_build_job_resolves_paths():
    """build_job should store absolute paths and the runner defaults."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "input.mov"
        video.write_bytes(b"x")
        out = Path(tmp) / "out"
        job = build_job(str(video), ["fox"], conf=0.3, model_path=str(video), output_dir=str(out))
        assert job["video_path"] == str(video.resolve())
        assert job["prompts"] == ["fox"]
        assert job["confidence"] == 0.3
        assert job["track"] is True
        assert job["output_dir"] == str(out)
        assert job["model_path"] == str(video)


def test_build_job_prompts_are_cleaned():
    """Blank prompts should be dropped."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "input.mp4"
        video.write_bytes(b"x")
        job = build_job(str(video), [" fox ", "", "  "])
        assert job["prompts"] == ["fox"]


def test_run_directory_is_unique():
    """Each run should get its own directory."""
    with tempfile.TemporaryDirectory() as tmp:
        first = run_directory(tmp, "obs_1")
        second = run_directory(tmp, "obs_1")
        assert first != second
        assert first.parent.name == "segmented"


def test_controller_does_not_import_ml_stack():
    """The GUI process must not import torch or ultralytics."""
    import boris.segmentation  # noqa: F401

    assert "ultralytics" not in sys.modules
    assert "torch" not in sys.modules


def test_estimate_total_frames_returns_zero_on_error():
    """estimate_total_frames should return 0 when ffprobe fails."""
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "input.mp4"
        video.write_bytes(b"x")
        assert estimate_total_frames(video) == 0


def test_open_in_file_manager_nonexistent_path():
    """open_in_file_manager should return False for non-existent paths."""
    with tempfile.TemporaryDirectory() as tmp:
        result = open_in_file_manager(Path(tmp) / "nonexistent")
        assert result is False


# --- Batch controller tests ---


def test_batch_controller_stores_jobs():
    """BatchSegmentationController should store its jobs list."""
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [
            {"video_path": str(Path(tmp) / "a.mp4"), "output_path": str(Path(tmp) / "a.mp4"), "classes": ["panda"]},
            {"video_path": str(Path(tmp) / "b.mp4"), "output_path": str(Path(tmp) / "b.mp4"), "classes": ["dog"]},
        ]
        controller = BatchSegmentationController(jobs)
        assert controller.jobs == jobs
        assert controller.results == []
        assert controller._cancelled is False


def test_batch_controller_cancel_sets_flag():
    """BatchSegmentationController.cancel() should set the cancellation flag."""
    controller = BatchSegmentationController([])
    assert controller._cancelled is False
    controller.cancel()
    assert controller._cancelled is True


def test_batch_controller_has_signals():
    """BatchSegmentationController should expose all expected signals."""
    controller = BatchSegmentationController([])
    assert hasattr(controller, "progress")
    assert hasattr(controller, "finished")
    assert hasattr(controller, "failed")
    assert hasattr(controller, "batch_progress")


def test_segmentation_controller_has_signals():
    """SegmentationController should expose progress and result signals."""
    controller = SegmentationController({"video_path": "x.mp4"})
    assert hasattr(controller, "progress")
    assert hasattr(controller, "finished_result")
    assert hasattr(controller, "failed")


def test_controller_preserves_full_result_before_finished_signal():
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / 'annotated.mp4'
        video.touch()
        result = {'output_video': str(video), 'output_dir': tmp, 'track_frame_counts': {'1': 10}}
        controller = SegmentationController({})
        received = []
        controller.finished_result.connect(lambda path: received.append((path, controller.result)))
        controller._done(result)
        assert received == [(str(video), result)]
        assert controller.result is result


# --- Main ---

if __name__ == "__main__":
    print("Running segmentation tests...")
    _run_test("test_default_model_path_is_well_formed", test_default_model_path_is_well_formed)
    _run_test("test_build_job_requires_prompts", test_build_job_requires_prompts)
    _run_test("test_build_job_resolves_paths", test_build_job_resolves_paths)
    _run_test("test_build_job_prompts_are_cleaned", test_build_job_prompts_are_cleaned)
    _run_test("test_run_directory_is_unique", test_run_directory_is_unique)
    _run_test("test_controller_does_not_import_ml_stack", test_controller_does_not_import_ml_stack)
    _run_test("test_estimate_total_frames_returns_zero_on_error", test_estimate_total_frames_returns_zero_on_error)
    _run_test("test_open_in_file_manager_nonexistent_path", test_open_in_file_manager_nonexistent_path)
    _run_test("test_batch_controller_stores_jobs", test_batch_controller_stores_jobs)
    _run_test("test_batch_controller_cancel_sets_flag", test_batch_controller_cancel_sets_flag)
    _run_test("test_batch_controller_has_signals", test_batch_controller_has_signals)
    _run_test("test_segmentation_controller_has_signals", test_segmentation_controller_has_signals)

    print(f"\n{_tests_passed}/{_tests_run} passed, {_tests_failed} failed")
    sys.exit(0 if _tests_failed == 0 else 1)
