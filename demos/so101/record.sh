#!/usr/bin/env bash
# Record teleop episodes with stock lerobot-record (v0.7.0). Dataset stays on the Pi (no Hub upload).
#   ./record.sh NAME "task sentence" [EPISODES=10] [EPISODE_S=60] [RESET_S=15]
# Running again with the same NAME appends EPISODES more.
# Keys (in this terminal): n = end episode / skip reset wait, r = re-record, q = stop.
# DRY_RUN=1 only parses the arguments and prints the config - nothing is connected.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"; . ./env.sh
NAME="${1:-}"; TASK="${2:-}"; EPISODES="${3:-10}"; EPISODE_S="${4:-60}"; RESET_S="${5:-15}"
FPS=20   # both cameras (KD-USB, MJPG) deliver 30 fps at 640x480; 20 kept so all episodes share one rate
[[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] && [ -n "$TASK" ] || { sed -n 2,6p "$0"; exit 1; }
ROOT="$HOME/so101/datasets/$NAME"

cam() { echo "{\"type\": \"opencv\", \"index_or_path\": \"$1\", \"width\": 640, \"height\": 480, \"fps\": $FPS, \"fourcc\": \"$2\"}"; }
ARGS=(--robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID"
      --robot.cameras="{\"top\": $(cam "$CAM_B" MJPG), \"wrist\": $(cam "$CAM_A" MJPG)}"
      --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID"
      --dataset.repo_id="local/$NAME" --dataset.root="$ROOT" --dataset.single_task="$TASK"
      --dataset.fps=$FPS --dataset.num_episodes="$EPISODES"
      --dataset.episode_time_s="$EPISODE_S" --dataset.reset_time_s="$RESET_S"
      --dataset.push_to_hub=false --display_data=false --play_sounds=false)
# STREAM=1 encodes video while recording (no pause after each episode, more CPU load during capture).
[ "${STREAM:-0}" = 1 ] && ARGS+=(--dataset.streaming_encoding=true --dataset.encoder_threads=2)
if [ -f "$ROOT/meta/info.json" ]; then ARGS+=(--resume=true); echo "Appending to existing dataset $ROOT"; fi

if [ "${DRY_RUN:-0}" = 1 ]; then
  python -c "
import sys, draccus
from lerobot.scripts.lerobot_record import RecordConfig
cfg = draccus.parse(RecordConfig, args=sys.argv[1:])
print(\"OK\", cfg.dataset.repo_id, cfg.dataset.root, repr(cfg.dataset.single_task), cfg.dataset.fps, cfg.dataset.num_episodes, list(cfg.robot.cameras), \"resume=\", cfg.resume)" "${ARGS[@]}"
  exit 0
fi

pgrep -f "python camera_server.py" >/dev/null && { echo "Stopping camera preview server (it holds the cameras)"; ./cameras.sh stop; sleep 1; }
echo "Free disk on the Pi: $(df -h --output=avail "$HOME" | tail -1 | tr -d " ")"
mkdir -p "$HOME/so101/datasets" logs
# SELF_RESET=timed: episode saves in the background during the timed reset; =1: self-paced reset (n ends it).
# Anything else: stock lerobot-record. See record_selfreset.py.
REC=(lerobot-record)
case "${SELF_RESET:-0}" in
  timed) REC=(python "$HOME/so101/record_selfreset.py"); echo "Saving each episode during the ${RESET_S}s reset" ;;
  1)     REC=(python "$HOME/so101/record_selfreset.py"); echo "Self-paced reset: n = save + reset, n again = next episode" ;;
esac
"${REC[@]}" "${ARGS[@]}" 2> >(tee "logs/record-$NAME-$(date +%Y%m%d-%H%M%S).log" >&2)
