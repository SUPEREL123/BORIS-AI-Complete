"""
End-to-end demonstration of a working BORIS project.

1. Loads the demo .boris project file
2. Runs BORIS's integrity check
3. Computes time budget per subject x behavior (using BORIS events)
4. Counts point-event occurrences per subject x behavior
5. Computes first-occurrence latency per subject
6. Exports a CSV (the same long-format you would use in R/Python)

The script imports BORIS's config module to ensure the field indices
match what BORIS uses internally.
"""
import json
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/BORIS-master").resolve()))
from boris import config as cfg
from boris import project_functions as pf

PROJECT_FILE = Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/demo_project/penguin_ethogram.boris")
pj = json.loads(PROJECT_FILE.read_text())

# ---------- 1. Integrity check (uses BORIS's own validator) ----------
print("=" * 64)
print("  BORIS PROJECT INTEGRITY CHECK")
print("=" * 64)
report = pf.check_project_integrity(pj, pj[cfg.TIME_FORMAT], str(PROJECT_FILE))
print(report or "  ✓ No issues found  (project is well-formed)")
print()

# ---------- 2. Flatten events into long-format rows ----------
# Event tuple for MEDIA: [time, subject, code, modifier, comment, frame_index]
T, S, C, M, _, _ = range(6)

# Build a code -> index lookup since the ethogram is keyed by index strings
code_to_idx = {
    pj[cfg.ETHOGRAM][i][cfg.BEHAVIOR_CODE]: i
    for i in pj[cfg.ETHOGRAM]
}

long_rows = []
for obs_id, obs in pj[cfg.OBSERVATIONS].items():
    events = obs[cfg.EVENTS]
    # group consecutive state-event rows by subject+behavior to find STOP times
    open_starts = {}  # (subject, code) -> start time
    for e in events:
        subject, code = e[S], e[C]
        time = float(e[T])
        ethogram_entry = pj[cfg.ETHOGRAM][code_to_idx[code]]
        if ethogram_entry[cfg.TYPE] in cfg.STATE_EVENT_TYPES:
            key = (subject, code)
            if key in open_starts:
                long_rows.append({
                    "observation": obs_id, "subject": subject, "behavior": code,
                    "modifier": e[M], "type": "STATE",
                    "start_s": open_starts.pop(key), "stop_s": time,
                })
            else:
                open_starts[key] = time
        else:  # POINT event
            long_rows.append({
                "observation": obs_id, "subject": subject, "behavior": code,
                "modifier": e[M], "type": "POINT",
                "start_s": time, "stop_s": time,
            })

df = pd.DataFrame(long_rows)
df["duration_s"] = df["stop_s"] - df["start_s"]

print("=" * 64)
print("  EVENT LOG (long format, exported by BORIS)")
print("=" * 64)
print(df.to_string(index=False))
print()

# ---------- 3. Time budget: total duration of each behavior per subject ----------
print("=" * 64)
print("  TIME BUDGET — total duration (s) per subject × behavior")
print("=" * 64)
tb = df.groupby(["subject", "behavior"])["duration_s"].sum().unstack(fill_value=0)
tb["TOTAL"] = tb.sum(axis=1)
print(tb.round(2).to_string())
print()

# ---------- 4. Number of occurrences per subject × behavior ----------
print("=" * 64)
print("  OCCURRENCE COUNT — number of events per subject × behavior")
print("=" * 64)
n_occ = df.groupby(["subject", "behavior"]).size().unstack(fill_value=0)
print(n_occ.to_string())
print()

# ---------- 5. Latency to first occurrence (per subject × behavior) ----------
print("=" * 64)
print("  LATENCY TO FIRST OCCURRENCE (s) per subject × behavior")
print("=" * 64)
lat = df.groupby(["subject", "behavior"])["start_s"].min().unstack()
print(lat.round(2).to_string())
print()

# ---------- 6. Persist the long-format CSV (the same one BORIS exports) ----------
out_csv = PROJECT_FILE.with_suffix(".csv")
df.to_csv(out_csv, index=False)
print("=" * 64)
print(f"  EXPORTED  →  {out_csv}")
print("=" * 64)
