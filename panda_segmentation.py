#!/usr/bin/env python3
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
SCRIPT_PATH = ROOT / "BORIS_ai_agent" / "panda_segmentation.py"

if not SCRIPT_PATH.exists():
    raise SystemExit(f"Could not find the segmentation script at: {SCRIPT_PATH}")

runpy.run_path(str(SCRIPT_PATH), run_name="__main__")
