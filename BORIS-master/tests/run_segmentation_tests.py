#!/usr/bin/env python3
"""
Run all segmentation-related tests without pytest.

Usage:
    python tests/run_segmentation_tests.py
"""

import importlib.util
import sys
import traceback
from pathlib import Path

# Make sure the boris package is importable.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    test_files = [
        ("test_segmentation", HERE / "test_segmentation.py"),
        ("test_segmentation_export", HERE / "test_segmentation_export.py"),
    ]

    total_run = 0
    total_passed = 0
    total_failed = 0

    for name, path in test_files:
        if not path.exists():
            print(f"SKIP: {name} (file not found: {path})")
            continue

        print(f"\n=== {name} ===")
        try:
            mod = _load_module(name, path)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL: could not import {name}: {exc}")
            traceback.print_exc()
            total_failed += 1
            continue

        # Run the test file's own `__main__` block. The module was loaded
        # under the name given above, so its __name__ is not "__main__";
        # re-execute the source with __name__ set accordingly.
        total_run += 1
        try:
            source = path.read_text(encoding="utf-8")
            mod.__dict__["__name__"] = "__main__"
            exec(compile(source, str(path), "exec"), mod.__dict__)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
            if code == 0:
                total_passed += 1
            else:
                total_failed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL: {name} crashed: {exc}")
            traceback.print_exc()
            total_failed += 1

    print(f"\n=== Summary ===")
    print(f"Test files run: {total_run}")
    print(f"Test files passed: {total_passed}")
    print(f"Test files failed: {total_failed}")

    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
