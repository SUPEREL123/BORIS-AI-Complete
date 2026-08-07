#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BORIS_ROOT="$ROOT/boris"
cd "$BORIS_ROOT"

export PYTHONPATH="$BORIS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export QT_QPA_PLATFORM=cocoa
export QT_MAC_WANTS_LAYER=1
export QT_PLUGIN_PATH="$ROOT/.venv-boris/lib/python3.12/site-packages/PySide6/Qt/plugins${QT_PLUGIN_PATH:+:$QT_PLUGIN_PATH}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$ROOT/.venv-boris/lib/python3.12/site-packages/PySide6/Qt/plugins/platforms"
export DYLD_FALLBACK_LIBRARY_PATH="$ROOT/.venv-boris/lib/python3.12/site-packages/PySide6/Qt/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
export DYLD_FRAMEWORK_PATH="$ROOT/.venv-boris/lib/python3.12/site-packages/PySide6/Qt/lib${DYLD_FRAMEWORK_PATH:+:$DYLD_FRAMEWORK_PATH}"

if [[ -f "$ROOT/.venv-boris/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT/.venv-boris/bin/activate"
fi

exec uv run --active --project "$BORIS_ROOT" boris-behav-obs "$@"
