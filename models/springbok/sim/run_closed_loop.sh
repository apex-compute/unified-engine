#!/usr/bin/env bash
# Closed-loop AlpaSim drive of comma.ai Springbok. Default: the cdb709 scene on the host (GPU).
#
#   models/springbok/sim/run_closed_loop.sh                      # cdb709, published weights on the GPU
#   BACKENDS=device models/springbok/sim/run_closed_loop.sh      # the same drive on the accelerator
#   BACKENDS="host device" ... cdb709 turn                       # several scenes / backends
#   DRIVE=plan ...                                               # follow the plan head instead of the action head
#   DESIRE=route ...                                             # turn pulses from the route (default: none)
#   SIM_STEPS=60 ...                                             # cap the drive (the 2.2 s logged lead-in counts)
#   EXTRA_ARGS="..." ...                                         # more wizard overrides
#
# The device backend loads models/springbok/springbok_bin/ (written by springbok_test.py).
set -u
SIM_DIR="$(cd "$(dirname "$0")" && pwd)"
ALPASIM="${ALPASIM:-$HOME/alpasim_197}"      # AlpaSim @ 58d2559, the commit of comma's model card
BACKENDS="${BACKENDS:-host}"
DRIVE="${DRIVE:-action}"
DESIRE="${DESIRE:-none}"
COOLDOWN="${COOLDOWN:-0.4}"                   # device: idle seconds after every model step
SIM_STEPS="${SIM_STEPS:-}"
STEPS_ARG=""; [ -n "$SIM_STEPS" ] && STEPS_ARG="runtime.simulation_config.n_sim_steps=$SIM_STEPS"
EXTRA_ARGS="${EXTRA_ARGS:-}"
TAG="${TAG:-}"                                # suffix for the run directory
OUT="${OUT:-$ALPASIM/springbok_closed_loop}"

declare -A SCENES=(
    [straight]="clipgt-02eadd92-02f1-46d8-86fe-a9e338fed0b6"     # 94 m straight
    [turn]="clipgt-07981e6a-22dd-4796-ad2f-1252037ecd28"         # 90 degree right turn, 107 m
    [bc2218]="clipgt-0ec1da73-99b4-4f0a-8266-6f696947b162"
    [cdb709]="clipgt-cdb709d1-2a69-4325-be3a-2a47f3e35481"       # long straight, then a left turn
    [5894f7]="clipgt-5894f7ff-cd15-49c5-9b6e-5152a8f21092"
)
NAMES=("$@")
[ ${#NAMES[@]} -eq 0 ] && NAMES=(cdb709)
for n in "${NAMES[@]}"; do
    [ -n "${SCENES[$n]:-}" ] || { echo "unknown scene '$n' (have: ${!SCENES[*]})"; exit 1; }
done
if pgrep -f "alpasim_[d]river.main" >/dev/null; then
    echo "a driver is already running (it holds port 6789); stop it first"; exit 1
fi

mkdir -p "$OUT"
DRIVER_PID=""; TAIL_PID=""
stop_driver() {
    [ -n "$DRIVER_PID" ] && kill -- -"$DRIVER_PID" 2>/dev/null
    [ -n "$TAIL_PID" ] && kill "$TAIL_PID" 2>/dev/null
    DRIVER_PID=""; TAIL_PID=""
    sleep 3
}
trap 'stop_driver; exit 130' INT TERM

# drive <backend: host|device> <scene name>
drive() {
    local backend=$1 name=$2 tag="$2_$1_$DRIVE$TAG" ready="Springbok on"
    local run="$OUT/$tag" log="$OUT/$tag.driver.log"
    [ "$backend" = device ] && ready="engines ready"
    rm -rf "$run" "$OUT/$tag.plans"
    echo; echo "=== $name on $backend (drive=$DRIVE): starting the driver ($(date +%T)) ==="
    cd "$ALPASIM" || exit 1
    SPRINGBOK_BACKEND=$backend SPRINGBOK_DRIVE=$DRIVE SPRINGBOK_DESIRE=$DESIRE SPRINGBOK_COOLDOWN=$COOLDOWN \
        SPRINGBOK_DUMP_DIR="$OUT/$tag.plans" \
        setsid uv run --no-sync --project src/driver python -u -m alpasim_driver.main \
        --config-path="$SIM_DIR/host_driver_config" --config-name=springbok > "$log" 2>&1 &
    DRIVER_PID=$!
    tail -n +1 -F "$log" 2>/dev/null | grep --line-buffered -E "^\[(device|host|springbok)\]|Traceback" &
    TAIL_PID=$!
    until grep -q "$ready" "$log" 2>/dev/null && grep -q "Starting\|Serving\|listening" "$log" 2>/dev/null; do
        kill -0 "$DRIVER_PID" 2>/dev/null || { echo "driver exited; see $log"; tail -5 "$log"; stop_driver; return 1; }
        sleep 2
    done
    sleep 3
    echo "=== $name on $backend: driving ($(date +%T)) ==="
    uv run --no-sync --project src/wizard alpasim_wizard deploy=local topology=1gpu driver=springbok \
        driver_source=external_static wizard.log_dir="$run" $STEPS_ARG $EXTRA_ARGS \
        "scenes.clip_ids=[\"${SCENES[$name]}\"]" > "$OUT/$tag.sim.log" 2>&1
    local rc=$?
    stop_driver
    echo "=== $name on $backend: simulator exit $rc ($(date +%T)); video: $(ls "$run"/aggregate/videos/all/*.mp4 2>/dev/null | head -1) ==="
    [ "$backend" = device ] && grep "^\[device\] step" "$log" | tail -1
    python3 - "$run" <<'PY'
import json, sys
try:
    r = json.load(open(sys.argv[1] + "/aggregate/results-summary.json"))["metrics_results"][0]
except Exception as exc:
    sys.exit(f"no results summary: {exc}")
keys = ("dist_traveled_m", "gt_dist_traveled_m", "collision_any", "collision_at_fault", "offroad",
        "lateral_dist_to_gt_trajectory", "progress")
print("    " + ", ".join(f"{k} {r[k]:.2f}" for k in keys if r.get(k) is not None))
PY
    return $rc
}

for name in "${NAMES[@]}"; do
    for backend in $BACKENDS; do
        drive "$backend" "$name"
    done
done
