#!/usr/bin/env bash
# One UI for the robot: FPGA policy server + both cameras + Start / Stop / Reset pose.
#   ~/so101/robot_ui.sh                  -> http://<pi>:8088  (VS Code: forward port 8088)
#   MODEL=x14_far ~/so101/robot_ui.sh    another compiled model (default x14_all; also switchable in the UI)
# Ctrl-C here stops the rollout and the server. Start and Reset MOVE THE ARM.
set -euo pipefail
cd /home/apex/so101
source ./env.sh
pgrep -f "python camera_server.py" >/dev/null && { echo "stopping the camera preview server (it holds the cameras)"; ./cameras.sh stop; sleep 1; }
pgrep -f "fpga_policy_server.py" >/dev/null && { echo "!! a policy server is already running (stop it first: it holds the FPGA)" >&2; exit 1; }
pgrep -f "robot_ui.py" >/dev/null && { echo "!! robot_ui is already running" >&2; exit 1; }
exec python robot_ui.py "$@"
