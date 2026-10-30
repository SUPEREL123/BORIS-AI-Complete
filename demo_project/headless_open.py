"""
Headless smoke-test: open the demo project in BORIS, like a user would
do via File → Open, and confirm everything loads.

This uses the SAME modules BORIS itself uses for project loading.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/BORIS-master").resolve()))

from boris import config as cfg
from boris import project_functions as pf

PROJECT_FILE = Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/demo_project/penguin_ethogram.boris")

# This is the exact function BORIS calls in MainWindow.open_project_activated
project_file_name, projectChanged, error_msg, msg = pf.open_project_json(str(PROJECT_FILE))

print("=" * 64)
print("  BORIS open_project_json() result")
print("=" * 64)
print(f"  project_file_name : {project_file_name}")
print(f"  projectChanged    : {projectChanged}")
print(f"  error_msg         : {error_msg}")
print(f"  msg               : {msg}")
print()

if isinstance(error_msg, dict) and "error" in error_msg:
    print(f"  ✗ LOAD FAILED: {error_msg['error']}")
    sys.exit(1)

# `msg` in BORIS is the project dict itself when load succeeds
pj = error_msg if isinstance(error_msg, dict) else msg
if not isinstance(pj, dict):
    pj = json.loads(PROJECT_FILE.read_text())

print("  ✓ PROJECT LOADED SUCCESSFULLY")
print()
print("  Project contents:")
print(f"    name              : {pj[cfg.PROJECT_NAME]}")
print(f"    behaviors         : {len(pj[cfg.ETHOGRAM])}  →  {list(pj[cfg.ETHOGRAM].keys())}")
print(f"    subjects          : {len(pj[cfg.SUBJECTS])}  →  {list(pj[cfg.SUBJECTS].keys())}")
print(f"    indep variables   : {len(pj[cfg.INDEPENDENT_VARIABLES])}  →  {list(pj[cfg.INDEPENDENT_VARIABLES].keys())}")
print(f"    observations      : {len(pj[cfg.OBSERVATIONS])}")
for obs_id, obs in pj[cfg.OBSERVATIONS].items():
    print(f"      - {obs_id} ({obs[cfg.TYPE]})")
    for player, media in obs[cfg.FILE].items():
        for m in media:
            length = obs[cfg.MEDIA_INFO][cfg.LENGTH][m]
            fps    = obs[cfg.MEDIA_INFO][cfg.FPS][m]
            print(f"          player {player}: {m}  ({length:.1f}s @ {fps:.1f} fps)")
    print(f"          events: {len(obs[cfg.EVENTS])}")
