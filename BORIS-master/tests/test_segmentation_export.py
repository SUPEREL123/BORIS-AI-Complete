"""
Tests for the segmentation metadata export module.

These tests use only the standard library so they can run without pytest.
"""

import csv
import json
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from boris.segmentation_export import (
    collect_segmentation_records,
    export_to_csv,
    export_to_json,
    export_segmentation_metadata,
)


def make_sample_project():
    """A minimal project dict with two observations, each with segmented videos."""
    return {
        "project_path": "/tmp/test.boris",
        "observations": {
            "obs1": {
                "media_info": {
                    "segmented_videos": [
                        "/tmp/segmented/obs1.avi",
                        "/tmp/segmented/obs1_v2.mp4",
                    ],
                },
            },
            "obs2": {
                "media_info": {
                    "segmented_videos": [
                        "/tmp/segmented/obs2.avi",
                    ],
                },
            },
            "obs3": {
                "media_info": {},  # no segmented videos
            },
        },
    }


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


def test_collects_all_records():
    pj = make_sample_project()
    records = collect_segmentation_records(pj)
    assert len(records) == 3, f"expected 3 records, got {len(records)}"


def test_record_fields():
    pj = make_sample_project()
    records = collect_segmentation_records(pj)
    for record in records:
        assert "observation_id" in record
        assert "segmented_path" in record
        assert "project_path" in record


def test_skips_observations_without_segmented_videos():
    pj = make_sample_project()
    records = collect_segmentation_records(pj)
    obs_ids = {r["observation_id"] for r in records}
    assert "obs3" not in obs_ids


def test_handles_missing_observations_key():
    records = collect_segmentation_records({})
    assert records == []


def test_handles_uppercase_keys():
    pj = {
        "OBSERVATIONS": {
            "obs1": {
                "MEDIA_INFO": {
                    "segmented_videos": ["/tmp/a.avi"],
                },
            },
        },
    }
    records = collect_segmentation_records(pj)
    assert len(records) == 1
    assert records[0]["observation_id"] == "obs1"


def test_writes_valid_json():
    with tempfile.TemporaryDirectory() as tmp:
        pj = make_sample_project()
        records = collect_segmentation_records(pj)
        out = Path(tmp) / "export.json"
        export_to_json(records, out)

        assert out.exists()
        with open(out) as f:
            data = json.load(f)
        assert "exported_at" in data
        assert data["record_count"] == 3
        assert len(data["records"]) == 3


def test_json_creates_parent_dirs():
    with tempfile.TemporaryDirectory() as tmp:
        pj = make_sample_project()
        records = collect_segmentation_records(pj)
        out = Path(tmp) / "nested" / "dirs" / "export.json"
        export_to_json(records, out)
        assert out.exists()


def test_writes_valid_csv():
    with tempfile.TemporaryDirectory() as tmp:
        pj = make_sample_project()
        records = collect_segmentation_records(pj)
        out = Path(tmp) / "export.csv"
        export_to_csv(records, out)

        assert out.exists()
        with open(out) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 3
        assert "observation_id" in rows[0]
        assert "segmented_path" in rows[0]


def test_csv_creates_parent_dirs():
    with tempfile.TemporaryDirectory() as tmp:
        pj = make_sample_project()
        records = collect_segmentation_records(pj)
        out = Path(tmp) / "nested" / "dirs" / "export.csv"
        export_to_csv(records, out)
        assert out.exists()


def test_infers_json_from_extension():
    with tempfile.TemporaryDirectory() as tmp:
        pj = make_sample_project()
        out = Path(tmp) / "export.json"
        result = export_segmentation_metadata(pj, out)
        assert result == out
        assert out.exists()
        with open(out) as f:
            data = json.load(f)
        assert data["record_count"] == 3


def test_infers_csv_from_extension():
    with tempfile.TemporaryDirectory() as tmp:
        pj = make_sample_project()
        out = Path(tmp) / "export.csv"
        result = export_segmentation_metadata(pj, out)
        assert result == out
        assert out.exists()


def test_explicit_format_overrides_extension():
    with tempfile.TemporaryDirectory() as tmp:
        pj = make_sample_project()
        out = Path(tmp) / "export.dat"
        result = export_segmentation_metadata(pj, out, fmt="json")
        assert result == out
        with open(out) as f:
            data = json.load(f)
        assert data["record_count"] == 3


def test_unsupported_format_raises():
    with tempfile.TemporaryDirectory() as tmp:
        pj = make_sample_project()
        out = Path(tmp) / "export.xml"
        try:
            export_segmentation_metadata(pj, out)
        except ValueError as exc:
            assert "Unsupported export format" in str(exc)
            return
        raise AssertionError("expected ValueError")


# --- Main ---

if __name__ == "__main__":
    print("Running segmentation export tests...")
    _run_test("test_collects_all_records", test_collects_all_records)
    _run_test("test_record_fields", test_record_fields)
    _run_test("test_skips_observations_without_segmented_videos", test_skips_observations_without_segmented_videos)
    _run_test("test_handles_missing_observations_key", test_handles_missing_observations_key)
    _run_test("test_handles_uppercase_keys", test_handles_uppercase_keys)
    _run_test("test_writes_valid_json", test_writes_valid_json)
    _run_test("test_json_creates_parent_dirs", test_json_creates_parent_dirs)
    _run_test("test_writes_valid_csv", test_writes_valid_csv)
    _run_test("test_csv_creates_parent_dirs", test_csv_creates_parent_dirs)
    _run_test("test_infers_json_from_extension", test_infers_json_from_extension)
    _run_test("test_infers_csv_from_extension", test_infers_csv_from_extension)
    _run_test("test_explicit_format_overrides_extension", test_explicit_format_overrides_extension)
    _run_test("test_unsupported_format_raises", test_unsupported_format_raises)

    print(f"\n{_tests_passed}/{_tests_run} passed, {_tests_failed} failed")
    sys.exit(0 if _tests_failed == 0 else 1)
