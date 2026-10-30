"""
Verify the demo project loads cleanly in BORIS and run analyses on it.

Uses BORIS's own modules for: integrity check, time budget, and
number-of-occurrences analysis — to prove the project file is
well-formed and produces real results.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/BORIS-master").resolve()))

from boris import config as cfg
from boris import project_functions as pf

PROJECT_FILE = Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/demo_project/penguin_ethogram.boris")

# ---------- 1. Load the project the same way BORIS loads it on open ----------
pj = json.loads(PROJECT_FILE.read_text())
print("=" * 60)
print("LOADED PROJECT")
print("=" * 60)
print(f"  name    : {pj[cfg.PROJECT_NAME]}")
print(f"  date    : {pj[cfg.PROJECT_DATE]}")
print(f"  version : {pj[cfg.PROJECT_VERSION]}")
print(f"  format  : {pj[cfg.TIME_FORMAT]}")
print()

# ---------- 2. Run BORIS's project integrity check ----------
print("=" * 60)
print("PROJECT INTEGRITY CHECK")
print("=" * 60)
result = pf.check_project_integrity(pj, pj[cfg.TIME_FORMAT], str(PROJECT_FILE))
print(result or "  ✓ All checks passed")
print()

# ---------- 3. Time budget analysis (per subject x behavior) ----------
print("=" * 60)
print("TIME BUDGET (per subject x behavior, seconds)")
print("=" * 60)
tb_results = pf.time_budget(
    selected_observations=list(pj[cfg.OBSERVATIONS].keys()),
    pj=pj,
    time_interval=0,           # 0 = entire observation
    include_modifiers=False,
    compact=False,
    separated_by_observation=False,
    separated_by_subject=True,
)
# tb_results is a list of dicts; one per subject
for row in tb_results:
    subj = row.get("subject", "ALL")
    print(f"  Subject: {subj}")
    for k, v in row.items():
        if k in ("subject", "observation"):
            continue
        if isinstance(v, (int, float)) and k.lower() not in ("total length",):
            print(f"    {k:>12}: {v:>8.2f} s")
    print()
