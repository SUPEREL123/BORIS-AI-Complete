#!/bin/bash
####################################################################################
# Start BORIS - double-click to run
# Simply forwards to the real launcher inside the BORIS project folder.
####################################################################################

BORIS_DIR="/Users/11EvanLam/Desktop/preface_class/2026/Jul/10_7(BORIS)/BORIS-master"
LAUNCH_CMD="'${BORIS_DIR}/run_boris.command'"

# Open a NEW Terminal window that stays open and keeps the BORIS GUI process alive
osascript <<EOF
tell application "Terminal"
    activate
    do script "${LAUNCH_CMD}"
end tell
EOF
