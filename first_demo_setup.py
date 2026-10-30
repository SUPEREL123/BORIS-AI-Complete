"""
Build a tiny BORIS project + write its integrity report to first_demo.txt.

Mirrors the spirit of the reference first_demo.txt (an integrity-check
report from a fresh project with deliberately unpaired state events).

Stops at the simple setup — does NOT do any video analysis.
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/BORIS-master").resolve()))
from boris import config as cfg
from boris import project_functions as pf

OUT_DIR = Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)")
PROJECT_FILE = OUT_DIR / "first_demo.boris"
REPORT_FILE  = OUT_DIR / "first_demo.txt"

# 1. Project scaffold (using BORIS's own schema)
pj = copy.deepcopy(cfg.EMPTY_PROJECT)
pj[cfg.PROJECT_NAME] = "first_demo"
pj[cfg.PROJECT_DESCRIPTION] = "Simple demo project for first_demo.txt"
pj[cfg.PROJECT_DATE] = "2026-10-09"
pj[cfg.TIME_FORMAT] = cfg.HHMMSS

# 2. Ethogram — 3 behaviors, all STATE (so unpaired events trigger)
pj[cfg.ETHOGRAM] = {
    "0": {
        "key": "f", "code": "forage", "type": cfg.STATE_EVENT,
        "description": "Looking for food",
        "color": "#32CD32", "category": "", "modifiers": "", "excluded": False,
    },
    "1": {
        "key": "s", "code": "swim", "type": cfg.STATE_EVENT,
        "description": "Active swimming",
        "color": "#1E90FF", "category": "", "modifiers": "", "excluded": False,
    },
    "2": {
        "key": "r", "code": "rest", "type": cfg.STATE_EVENT,
        "description": "Resting at surface",
        "color": "#FFA500", "category": "", "modifiers": "", "excluded": False,
    },
}

# 3. Subjects — one with a name, one with "No focal subject" (empty string)
pj[cfg.SUBJECTS] = {
    "0": {"key": "1", "name": "Coco",  "description": "Bottlenose dolphin, adult female"},
    "1": {"key": "2", "name": "Maui",  "description": "Bottlenose dolphin, adult male"},
}

# 4. One observation with deliberately unpaired state events.
# Event tuple for MEDIA: [time, subject, code, modifier, comment, frame_index]
T, S, C = 0, 1, 2
pj[cfg.OBSERVATIONS] = {
    "dolphin": {
        cfg.TYPE: cfg.MEDIA,
        cfg.DESCRIPTION: "Pool session, 10 seconds, no media file",
        cfg.FILE: {},            # no media — pure event-log demo
        cfg.MEDIA_INFO: {"length": {}, "fps": {}, "hasAudio": {}, "hasVideo": {}},
        cfg.TIME_OFFSET: 0.0,
        cfg.EVENTS: [
            # Coco: forage at 2.0s (no STOP) — UNPAIRED
            [2.000, "Coco", "forage", "", "", 0],
            # Coco: swim at 4.0s, swim at 6.0s (no STOP) — UNPAIRED
            [4.000, "Coco", "swim",   "", "", 0],
            [6.000, "Coco", "swim",   "", "", 0],
            # No-focal-subject: forage at 1.5s (no STOP) — UNPAIRED
            [1.500, "",     "forage", "", "", 0],
            # Maui: rest at 3.0s, rest at 7.0s — properly paired
            [3.000, "Maui", "rest",   "", "", 0],
            [7.000, "Maui", "rest",   "", "", 0],
        ],
    }
}

# 5. Save project
PROJECT_FILE.write_text(json.dumps(pj, default=lambda o: float(o) if hasattr(o, "__float__") else str(o), indent=2))
print(f"Wrote project: {PROJECT_FILE}  ({PROJECT_FILE.stat().st_size} bytes)")

# 6. Run BORIS's state-event check and write the report
obs_id = "dolphin"
ok, msg = pf.check_state_events_obs(
    obs_id,
    pj[cfg.ETHOGRAM],
    pj[cfg.OBSERVATIONS][obs_id],
    pj[cfg.TIME_FORMAT],
)

# Format the report like the reference (simple text, no HTML tags)
if ok:
    report = msg
else:
    # msg contains <b>...</b> tags — strip them to match the reference style
    import re
    clean = re.sub(r"</?b>", "", msg)
    # Convert <br> tags to newlines
    clean = clean.replace("<br>", "\n")
    report = f"Some issues were found in the project\n\nObservation: {obs_id}\n{clean}"

REPORT_FILE.write_text(report)
print(f"Wrote report : {REPORT_FILE}")
print()
print("=" * 50)
print("first_demo.txt contents:")
print("=" * 50)
print(report)
