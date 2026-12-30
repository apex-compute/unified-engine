#!/usr/bin/env bash
# Stock lerobot calibration.   ./calibrate.sh follower | leader
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
case "${1:-}" in
  follower) exec lerobot-calibrate --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" ;;
  leader)   exec lerobot-calibrate --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID" ;;
  *) echo "usage: $0 follower|leader" >&2; exit 1 ;;
esac
