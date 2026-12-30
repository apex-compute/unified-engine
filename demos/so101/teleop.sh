#!/usr/bin/env bash
# Stock lerobot teleoperation, no cameras, records nothing.
#   ./teleop.sh        until Ctrl-C
#   ./teleop.sh 30     for 30 seconds
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ARGS=(--robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID"
      --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID"
      --fps=30)
[ -n "${1:-}" ] && ARGS+=(--teleop_time_s="$1")
exec lerobot-teleoperate "${ARGS[@]}"
