#!/usr/bin/env bash
# Run the remote ACT policy on the follower.
#
#   ./rollout.sh                      # defaults below
#   ./rollout.sh --duration=30        # any extra args are passed straight to lerobot-rollout
#   SERVER=192.168.1.134:7448 ./rollout.sh
#
# Reset the arm first:  python reset_pose.py   (training start pose, holds torque)
# THE ARM MOVES. Be beside it. Ctrl-C stops the loop and returns the arm to where it started.
set -euo pipefail
cd /home/apex/so101
source ./env.sh

SERVER=${SERVER:-192.168.1.129:7448}
DEPLOYMENT=${DEPLOYMENT:-x14_lid}
SEMANTICS=${SEMANTICS:-so101_lid_v1}
TASK=${TASK:-"pick up the lid"}
FPS=${FPS:-20}                       # the policy was trained at 20 fps; the server plays chunks at 20
MAX_REL=${MAX_REL:-none}             # per-step clamp per joint; none = no clamp (matches data collection). e.g. MAX_REL=20 ./rollout.sh
DURATION=${DURATION:-0}              # 0 = run until Ctrl-C
REFILL=${REFILL:-0.1}                 # playback floor (s), must be > 0. With REPLAN_S>0 this is only a starvation fallback
REPLAN_S=${REPLAN_S:-0.4}              # force a new chunk request every N s (aligned replace, no blend). 0 = floor-only
BLEND_STEPS=${BLEND_STEPS:-0}          # 0 = plain aligned merge (new chunk replaces queue). >0 = exponential temporal ensemble over that many steps
BLEND_W=${BLEND_W:-0.3}               # weight of the NEW chunk per merge (lower = smoother, stickier commitments; ACT-style)
BLEND_COMPONENTS='["shoulder_pan.pos","shoulder_lift.pos","elbow_flex.pos","wrist_flex.pos","wrist_roll.pos","gripper.pos"]'
STALL_S=${STALL_S:-6}                  # watchdog: if the arm sits still this long with the gripper open, return to start pose (0 = off)
ENVELOPE_S=${ENVELOPE_S:-2}            # guard: arm > 2 deg outside the training joint envelope for this long -> return to start pose (0 = off)
OBS_AGE=${OBS_AGE:-12}                # max_observation_age_s; must exceed horizon + queue (5 s chunks need > 5)

cam() { echo "{\"type\": \"opencv\", \"index_or_path\": \"$1\", \"width\": 640, \"height\": 480, \"fps\": $FPS, \"fourcc\": \"$2\"}"; }

for d in "$FOLLOWER_PORT" "$CAM_A" "$CAM_B"; do
  [ -e "$d" ] || { echo "!! missing $d" >&2; exit 1; }
done
HOLD=$(fuser "$FOLLOWER_PORT" 2>/dev/null | xargs || true)
[ -z "$HOLD" ] || { echo "!! bus held by PID $HOLD" >&2; exit 1; }

BLEND_FLAGS=""; [ "$BLEND_STEPS" -gt 0 ] 2>/dev/null && BLEND_FLAGS="--inference.chunk_merge=aligned --inference.blend_steps=$BLEND_STEPS --inference.blend_weight=$BLEND_W --inference.blend_components=$BLEND_COMPONENTS"
MAX_REL_FLAG=""; case "$MAX_REL" in ""|none|None|0) MAX_REL="none" ;; *) MAX_REL_FLAG="--robot.max_relative_target=$MAX_REL" ;; esac
echo "rollout: server=$SERVER deployment=$DEPLOYMENT fps=$FPS max_rel=$MAX_REL refill=$REFILL replan_s=$REPLAN_S blend=$BLEND_STEPS/$BLEND_W stall_s=$STALL_S envelope_s=$ENVELOPE_S duration=$DURATION task='$TASK'"
export STALL_S ENVELOPE_S REPLAN_S; exec python "$(dirname "$0")/rollout_log.py" \
  --strategy.type=base \
  --inference.type=remote \
  --inference.endpoint="tcp/$SERVER" \
  --inference.deployment="$DEPLOYMENT" \
  --inference.semantics="$SEMANTICS" \
  --inference.encoding=jpeg --inference.refill_seconds="$REFILL" --inference.max_observation_age_s="$OBS_AGE" \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.cameras="{\"top\": $(cam "$CAM_B" MJPG), \"wrist\": $(cam "$CAM_A" MJPG)}" \
  $MAX_REL_FLAG $BLEND_FLAGS \
  --fps="$FPS" --duration="$DURATION" --task="$TASK" \
  "$@"
