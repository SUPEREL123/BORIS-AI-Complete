#!/bin/bash
####################################################################################
# Start BORIS - double-click to run
#
# Fixes applied automatically at every launch:
#   1. Clears the macOS `hidden` BSD flag that iCloud Desktop sync sets on venv
#      files (Qt skips hidden files when scanning for platform plugins, which
#      causes the "Could not find the Qt platform plugin cocoa" error).
#   2. Unsets stale VIRTUAL_ENV / PYTHONHOME / PYTHONPATH.
#   3. Runs the venv python directly (no `uv run`, so deps are never re-resolved).
####################################################################################

BORIS_DIR="$(cd "$(dirname "$0")" && pwd)"

# --- Fix 1: clear hidden flags on Qt plugins (fast, only if needed) ---------------
PLUGINS_DIR="${BORIS_DIR}/.venv/lib/python3.13/site-packages/PySide6/Qt/plugins"
if [ -d "${PLUGINS_DIR}" ] && find "${PLUGINS_DIR}" -flags +hidden -print -quit 2>/dev/null | grep -q .; then
    echo "[*] Clearing macOS 'hidden' flags on Qt plugins..."
    chflags -R nohidden "${PLUGINS_DIR}"
fi

# --- Launch ----------------------------------------------------------------------
cd "${BORIS_DIR}" || exit 1
echo "[*] Starting BORIS..."
exec env -u VIRTUAL_ENV -u PYTHONHOME -u PYTHONPATH \
    ./.venv/bin/python3 start_boris.py "$@"
