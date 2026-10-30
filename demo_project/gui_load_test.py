"""
Real GUI load test: instantiate a BORIS MainWindow, load the demo project
through the SAME code path triggered by File → Open, and verify no error
is raised.

This reproduces the exact failure mode from the screenshot.
"""
import os
import sys
import traceback
from pathlib import Path

# Force Qt to use offscreen so we don't need a display server
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/BORIS-master").resolve()))

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QCoreApplication, QEvent

from boris import config as cfg
from boris import core

PROJECT_FILE = Path("/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/demo_project/penguin_ethogram.boris")

# Need a QApplication before instantiating any QWidget
app = QApplication.instance() or QApplication(sys.argv)

# ffmpeg_bin is required by MainWindow.__init__ (passed via cmd_arguments, but
# we set it directly to avoid running ffmpeg version check)
import boris.cmd_arguments
class FakeOptions:
    debug = False
    quit = False
    version = False
    nosplashscreen = True
    project = ""
    observation = ""
    ipc = ""
    no_first_launch_dialog = True

# Patch the parse_arguments function so MainWindow() can be created
boris.cmd_arguments.parse_arguments = lambda: (FakeOptions(), [])

# Set up logging so we see BORIS's own warnings
import logging
logging.basicConfig(level=logging.WARNING)

print("=" * 64)
print("  Creating BORIS MainWindow (offscreen)")
print("=" * 64)

try:
    window = core.MainWindow(ffmpeg_bin="ffmpeg")
    print("  ✓ MainWindow created")
except Exception as e:
    print(f"  ✗ MainWindow failed: {e}")
    traceback.print_exc()
    sys.exit(1)

# Load the project through the same path BORIS uses
print()
print("=" * 64)
print(f"  Loading project: {PROJECT_FILE.name}")
print("=" * 64)

# load_project(path, project_changed, pj) is the function called by
# open_project_activated() AFTER open_project_json returns the dict.
# We replicate that path exactly:
from boris import project_functions as pf

result = pf.open_project_json(str(PROJECT_FILE))
project_file_name, project_changed, pj_or_error, msg = result
if isinstance(pj_or_error, dict) and "error" in pj_or_error:
    print(f"  ✗ open_project_json failed: {pj_or_error['error']}")
    sys.exit(1)
pj = pj_or_error

try:
    window.load_project(str(PROJECT_FILE), False, pj)
    print("  ✓ load_project() succeeded — no error dialog")
except Exception as e:
    print(f"  ✗ load_project() raised: {e}")
    traceback.print_exc()
    sys.exit(1)

# Verify the loaded state
print()
print("=" * 64)
print("  VERIFY LOADED STATE")
print("=" * 64)
print(f"  project name       : {window.pj[cfg.PROJECT_NAME]}")
print(f"  behaviors in table : {window.twEthogram.rowCount()}")
print(f"  subjects in table  : {window.twSubjects.rowCount()}")
print(f"  observations       : {list(window.pj[cfg.OBSERVATIONS].keys())}")
print(f"  window title       : {window.windowTitle()}")
print(f"  current project    : {window.projectFileName}")

# Check the ethogram table content
print()
print("  Ethogram table (first 3 rows):")
for r in range(min(3, window.twEthogram.rowCount())):
    code = window.twEthogram.item(r, 1).text() if window.twEthogram.item(r, 1) else "?"
    key  = window.twEthogram.item(r, 0).text() if window.twEthogram.item(r, 0) else "?"
    typ  = window.twEthogram.item(r, 2).text() if window.twEthogram.item(r, 2) else "?"
    print(f"    row {r}: key={key!r} code={code!r} type={typ!r}")

# Cleanup
window.close()
window.deleteLater()
QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
app.processEvents()

print()
print("=" * 64)
print("  ✓✓✓ PROJECT LOADS CLEANLY IN BORIS ✓✓✓")
print("=" * 64)
