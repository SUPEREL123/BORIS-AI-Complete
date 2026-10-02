#!/bin/bash
####################################################################################
# Start BORIS on macOS                                                            #
# Run with: ./run_boris.command or double-click in Finder                          #
####################################################################################

set -euo pipefail

# Clear stale env vars that may point to a different Python venv
unset VIRTUAL_ENV
unset PYTHONHOME
unset PYTHONPATH
unset CONDA_PREFIX
unset CONDA_DEFAULT_ENV

# Path to Python 3.13 installed by uv (avoiding the broken /usr/bin/python3.8 in PATH)
UV_PYTHON_BIN="/Users/11EvanLam/.local/share/uv/python/cpython-3.13.5-macos-aarch64-none/bin"

if [[ ! -x "${UV_PYTHON_BIN}/python3.13" ]]; then
    echo "[!] Python 3.13 not found at ${UV_PYTHON_BIN}"
    echo "[*] Installing via uv..."
    uv python install 3.13
fi

# Move into the project directory
cd "$(dirname "$0")"

echo "[*] Starting BORIS..."
exec env -u VIRTUAL_ENV -u PYTHONHOME -u PYTHONPATH \
    ./.venv/bin/python3 start_boris.py "$@"
