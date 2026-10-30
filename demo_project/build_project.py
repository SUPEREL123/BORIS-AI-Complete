"""
Build a working BORIS animal-behavior project end-to-end.

This script:
  1. Creates an EMPTY_PROJECT in the same format BORIS uses internally
  2. Adds an ethogram (catalog of behaviors)
  3. Adds subjects
  4. Adds independent variables
  5. Adds an observation linked to the demo video
  6. Logs the events (forage, rest, vocalize) with realistic timestamps
  7. Saves the project as a .boris JSON file that BORIS can open

Run from the BORIS-master venv (has the boris package installed).
"""
import copy
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

# Use the BORIS package directly to guarantee schema compatibility
sys.path.insert(0, str(Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/BORIS-master").resolve()))
from boris import config as cfg

# Use BORIS's own decimal->float serializer (handles Decimal in timestamps)
def decimal_default(obj):
    if isinstance(obj, Decimal):
        return float(obj)
    raise TypeError


PROJECT_DIR = Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/demo_project")
VIDEO_REL = "media/penguin_demo.mp4"
PROJECT_FILE = PROJECT_DIR / "penguin_ethogram.boris"

# ---------------------------------------------------------------------------
# 1. Start from BORIS's EMPTY_PROJECT (correct schema, all required keys)
# ---------------------------------------------------------------------------
pj = copy.deepcopy(cfg.EMPTY_PROJECT)

pj[cfg.PROJECT_NAME] = "Penguin ethogram demo"
pj[cfg.PROJECT_DESCRIPTION] = (
    "Demo project: a synthetic 60s video of one penguin with on-screen "
    "behaviour labels (forage / rest / vocalize). Two subjects, one "
    "observation. Used to demonstrate the BORIS project workflow."
)
pj[cfg.PROJECT_DATE] = "2026-10-02"
pj[cfg.TIME_FORMAT] = cfg.HHMMSS

# ---------------------------------------------------------------------------
# 2. Ethogram (5 behaviors: 3 state events + 2 point events)
#
# NOTE: BORIS stores the ethogram as an ordered dict keyed by string
# row index ("0", "1", "2", ...). The behavior code (e.g. "forage") is
# a FIELD inside each row dict, not the dict key.
# ---------------------------------------------------------------------------
behaviors = [
    {
        "key": "f",
        "code": "forage",
        "type": cfg.STATE_EVENT,
        "description": "Active swimming, pecking at substrate, head below horizontal",
        "color": "#32CD32",
        "category": "",
        "modifiers": "",
        "excluded": False,
    },
    {
        "key": "r",
        "code": "rest",
        "type": cfg.STATE_EVENT,
        "description": "Stationary, eyes open, head upright",
        "color": "#FFA500",
        "category": "",
        "modifiers": "",
        "excluded": False,
    },
    {
        "key": "v",
        "code": "vocalize",
        "type": cfg.POINT_EVENT,
        "description": "Any audible call",
        "color": "#DC143C",
        "category": "",
        "modifiers": "",
        "excluded": False,
    },
    {
        "key": "a",
        "code": "aggression",
        "type": cfg.POINT_EVENT,
        "description": "Chase, peck, or flipper-strike another bird",
        "color": "#8B0000",
        "category": "",
        "modifiers": "",
        "excluded": False,
    },
    {
        "key": "p",
        "code": "preen",
        "type": cfg.STATE_EVENT,
        "description": "Bill on own feathers",
        "color": "#1E90FF",
        "category": "",
        "modifiers": "",
        "excluded": False,
    },
]
pj[cfg.ETHOGRAM] = {str(i): b for i, b in enumerate(behaviors)}

# ---------------------------------------------------------------------------
# 3. Subjects
# Same convention: dict keyed by string row index.
# ---------------------------------------------------------------------------
subjects = [
    {"key": "1", "name": "P01", "description": "Adult female, ID band"},
    {"key": "2", "name": "P02", "description": "Adult male, ID band"},
]
pj[cfg.SUBJECTS] = {str(i): s for i, s in enumerate(subjects)}

# ---------------------------------------------------------------------------
# 4. Independent variables
# ---------------------------------------------------------------------------
pj[cfg.INDEPENDENT_VARIABLES] = {
    "sex": {
        "label": "Sex",
        "description": "Biological sex of the focal subject",
        "type": "text",
        "default value": "",
        "possible values": "M;F",
    },
    "season": {
        "label": "Season",
        "description": "Breeding vs non-breeding",
        "type": "text",
        "default value": "non-breeding",
        "possible values": "breeding;non-breeding",
    },
}

# ---------------------------------------------------------------------------
# 5. Probe the video for length / fps / audio / video (BORIS does this too)
# ---------------------------------------------------------------------------
video_abs = (PROJECT_DIR / VIDEO_REL).resolve()
probe = json.loads(
    subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-print_format", "json",
            "-show_streams", "-show_format",
            str(video_abs),
        ]
    ).decode()
)
fps = float(next(s["avg_frame_rate"] for s in probe["streams"] if s["codec_type"] == "video").split("/")[0]) \
      / float(next(s["avg_frame_rate"] for s in probe["streams"] if s["codec_type"] == "video").split("/")[1])
length = float(probe["format"]["duration"])
has_audio = any(s["codec_type"] == "audio" for s in probe["streams"])
has_video = any(s["codec_type"] == "video" for s in probe["streams"])

# ---------------------------------------------------------------------------
# 6. Build the observation: a single 60s clip, with all the events logged
# ---------------------------------------------------------------------------
# MEDIA observation tuple format (from PJ_OBS_FIELDS[MEDIA]):
#   0: time, 1: subject, 2: code, 3: modifier, 4: comment, 5: frame index
# STATE events come as PAIRS of rows (START, STOP)
# POINT events come as single rows

events = [
    # P01 forages from 0 to 15s (state event = 2 rows: START + STOP)
    [Decimal("0.00"),  "P01", "forage",   "", "", 0],
    [Decimal("15.00"), "P01", "forage",   "", "", int(15 * fps)],

    # P01 rests from 15 to 30s
    [Decimal("15.00"), "P01", "rest",     "", "", int(15 * fps)],
    [Decimal("30.00"), "P01", "rest",     "", "", int(30 * fps)],

    # P02 seen in the background resting from 18 to 28s
    [Decimal("18.00"), "P02", "rest",     "", "", int(18 * fps)],
    [Decimal("28.00"), "P02", "rest",     "", "", int(28 * fps)],

    # P01 forages again 30-45s
    [Decimal("30.00"), "P01", "forage",   "", "", int(30 * fps)],
    [Decimal("45.00"), "P01", "forage",   "", "", int(45 * fps)],

    # P01 vocalizes three times (point events)
    [Decimal("47.20"), "P01", "vocalize", "", "loud call",  int(47.20 * fps)],
    [Decimal("50.50"), "P01", "vocalize", "", "",            int(50.50 * fps)],
    [Decimal("53.80"), "P01", "vocalize", "", "soft trill",  int(53.80 * fps)],

    # P01 rests 55-60s
    [Decimal("55.00"), "P01", "rest",     "", "", int(55 * fps)],
    [Decimal("60.00"), "P01", "rest",     "", "", int(60 * fps)],
]

observation = {
    cfg.TYPE: cfg.MEDIA,
    cfg.DESCRIPTION: "Single 60s demo clip, labelled in the video itself",
    cfg.FILE: {"1": [VIDEO_REL]},  # player 1, relative path
    cfg.MEDIA_INFO: {
        cfg.LENGTH: {VIDEO_REL: length},
        cfg.FPS:    {VIDEO_REL: fps},
        cfg.HAS_AUDIO: {VIDEO_REL: has_audio},
        cfg.HAS_VIDEO: {VIDEO_REL: has_video},
    },
    cfg.TIME_OFFSET: 0.0,
    cfg.EVENTS: events,
}

pj[cfg.OBSERVATIONS] = {
    "2026-10-02_tankA_demo": observation,
}

# ---------------------------------------------------------------------------
# 7. Save the project as a .boris JSON file (same writer as BORIS uses)
# ---------------------------------------------------------------------------
PROJECT_FILE.write_text(json.dumps(pj, default=decimal_default, indent=2))
print(f"Wrote {PROJECT_FILE}  ({PROJECT_FILE.stat().st_size} bytes)")
print(f"  - {len(pj[cfg.ETHOGRAM])} behaviors, "
      f"{len(pj[cfg.SUBJECTS])} subjects, "
      f"{len(pj[cfg.INDEPENDENT_VARIABLES])} independent variables")
print(f"  - {len(pj[cfg.OBSERVATIONS])} observation(s)")
print(f"  - {len(events)} event rows ({sum(1 for e in events if e[2]=='vocalize')} point events, "
      f"{sum(1 for e in events if e[2] in ('forage','rest'))} state-event rows for "
      f"{(len(events) - sum(1 for e in events if e[2]=='vocalize')) // 2} state behaviors)")
print(f"  - Video: {VIDEO_REL}  (length={length:.2f}s, fps={fps:.1f}, audio={has_audio})")
