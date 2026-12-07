#!/usr/bin/env bash
# Closed-loop AlpaSim drive of Alpamayo 2 Edge on the FPGA. Default: the turn scene only.
#
#   models/alpamayo2_edge/sim/run_closed_loop.sh                 # turn on the FPGA
#   models/alpamayo2_edge/sim/run_closed_loop.sh straight        # another scene
#   SEED=1000 COOLDOWN=15 ALPASIM=~/alpasim models/alpamayo2_edge/sim/run_closed_loop.sh turn
#   BACKENDS="device host" ...                                   # also the GPU device-equivalent drive
#   BACKENDS=stock ... straight turn                             # NVIDIA's published model on the GPU (no board)
#   BACKENDS=cached ...                                          # FPGA with the frame cache: only frames not seen in an
#                                                                # earlier plan go through vision (edge_device_cached.py)
#   PLAN_HZ=10 ...                                               # replan every 0.1 s (AlpaSim default) instead of 0.5 s; own OUT dir
#   MODEL=apex ... straight turn                                 # apex-alpamini (models/apex-alpamini, apex_device.py) instead
#                                                                # of Alpamayo 2 Edge; backend default: cached (frame cache on)
#
# If the board dies mid-drive the FPGA driver says so and waits: reset the board, then
# `touch ~/a2e_resume` in another shell. Do not stop this script -- the drive resumes at the same plan.
set -u
SIM_DIR="$(cd "$(dirname "$0")" && pwd)"
ALPASIM="${ALPASIM:-$HOME/alpasim}"
SEED="${SEED:-1000}"
COOLDOWN="${COOLDOWN:-15}"          # idle seconds between FPGA plans (the board overheats back to back)
MODEL="${MODEL:-edge}"               # edge: Alpamayo 2 Edge | apex: apex-alpamini
PLAN_HZ="${PLAN_HZ:-2}"              # plans per sim second: 2 (our default, 0.5 s) | 10 (AlpaSim's default, NVIDIA's Alpamayo setup)
case "$PLAN_HZ" in 2|4|5|10) ;; *) echo "PLAN_HZ must be 2, 4, 5 or 10 (the 2.0 s logged lead-in must be whole steps)"; exit 1 ;; esac
CONTROL_US=$((1000000 / PLAN_HZ)); export PLAN_DT=$(python3 -c "print(1/$PLAN_HZ)")
HZ_TAG=""; [ "$PLAN_HZ" != 2 ] && HZ_TAG="_${PLAN_HZ}hz"
SIM_STEPS="${SIM_STEPS:-}"           # cap the drive at this many control steps (the logged 2.0 s lead-in counts); empty: the whole scene
STEPS_ARG=""; [ -n "$SIM_STEPS" ] && STEPS_ARG="runtime.simulation_config.n_sim_steps=$SIM_STEPS"
EXTRA_ARGS="${EXTRA_ARGS:-}"         # more wizard overrides, e.g. EXTRA_ARGS="defines.nre_max_workers=1"
case "$MODEL" in
    edge) OUT="${OUT:-$ALPASIM/a2e_closed_loop$HZ_TAG}"; DEFAULT_BACKENDS=device ;;
    apex) OUT="${OUT:-$ALPASIM/apex_closed_loop$HZ_TAG}"; DEFAULT_BACKENDS=cached ;;
    *) echo "MODEL must be edge or apex"; exit 1 ;;
esac
BACKENDS="${BACKENDS:-$DEFAULT_BACKENDS}"

declare -A SCENES=(
    [straight]="clipgt-02eadd92-02f1-46d8-86fe-a9e338fed0b6"     # 94 m straight
    [turn]="clipgt-07981e6a-22dd-4796-ad2f-1252037ecd28"         # 90 degree right turn, 107 m
    [bc2218]="clipgt-0ec1da73-99b4-4f0a-8266-6f696947b162"       # scene uuid bc2218df-d75f-41cd-941d-d3414e12b059 (26.04 release)
    [cdb709]="clipgt-cdb709d1-2a69-4325-be3a-2a47f3e35481"       # long straight, then a left turn (26.01 / 25.07 release)
    [5894f7]="clipgt-5894f7ff-cd15-49c5-9b6e-5152a8f21092"       # scene uuid ea1e141b-0466-4f1c-aab7-a280c20d2c7c (26.04 release)
)
NAMES=("$@")
[ ${#NAMES[@]} -eq 0 ] && NAMES=(turn)
for n in "${NAMES[@]}"; do
    [ -n "${SCENES[$n]:-}" ] || { echo "unknown scene '$n' (have: ${!SCENES[*]})"; exit 1; }
done
if pgrep -f "alpasim_[d]river.main" >/dev/null; then
    echo "a driver is already running (it holds port 6789); stop it first"; exit 1
fi

mkdir -p "$OUT"
echo "$COOLDOWN" > "$HOME/a2e_cooldown"
rm -f "$HOME/a2e_resume"
DRIVER_PID=""
stop_driver() {
    [ -n "$DRIVER_PID" ] && kill -- -"$DRIVER_PID" 2>/dev/null
    [ -n "${TAIL_PID:-}" ] && kill "$TAIL_PID" 2>/dev/null
    DRIVER_PID=""; TAIL_PID=""
    sleep 3
}
trap 'stop_driver; exit 130' INT TERM

# drive <backend: device|cached|host|stock> <scene name>
drive() {
    local backend=$1 name=$2 tag="$2_$1" ready="engines ready"
    local run="$OUT/$tag" log="$OUT/$tag.driver.log"
    local a2e_backend=$backend equiv=1 cache=0
    [ "$backend" = stock ] && { a2e_backend=host; equiv=0; }      # stock: NVIDIA's published model on the GPU
    [ "$backend" = cached ] && { a2e_backend=device; cache=1; }   # cached: the FPGA, reusing frames seen in earlier plans
    [ "$a2e_backend" = host ] && ready="Starting alpamayo2_edge driver"
    rm -rf "$run" "$OUT/$tag.plans"
    echo; echo "=== $name on $backend ($MODEL): starting the driver ($(date +%T)) ==="
    cd "$ALPASIM" || exit 1
    A2E_MODEL=$MODEL A2E_BACKEND=$a2e_backend A2E_HOST_EQUIV=$equiv A2E_VISION_CACHE=$cache A2E_SEED=$SEED A2E_DUMP_DIR="$OUT/$tag.plans" \
        setsid uv run --no-sync --project src/driver python -u -m alpasim_driver.main \
        --config-path="$SIM_DIR/host_driver_config" --config-name=alpamayo2_edge > "$log" 2>&1 &
    DRIVER_PID=$!
    tail -n +1 -F "$log" 2>/dev/null | grep --line-buffered -E "^\[device\] (inference|reset|resuming|[0-9] engines|start-up|LM stream|vision program)|^\[host\]|Traceback" &
    TAIL_PID=$!
    until grep -q "$ready" "$log" 2>/dev/null; do
        kill -0 "$DRIVER_PID" 2>/dev/null || { echo "driver exited; see $log"; tail -5 "$log"; stop_driver; return 1; }
        sleep 2
    done
    [ "$a2e_backend" = host ] && sleep 5
    echo "=== $name on $backend: driving ($(date +%T)) ==="
    local scene_key=scene_ids driver_cfg=alpamayo2_edge           # AlpaSim >= 0.197: clip_ids, and it ships its
    grep -rqs "clip_ids" "$ALPASIM/src/wizard/configs/base_config.yaml" && { scene_key=clip_ids; driver_cfg=apex_edge; }  # own alpamayo2_edge config
    uv run --no-sync --project src/wizard alpasim_wizard deploy=local topology=1gpu driver=$driver_cfg \
        driver_source=external_static wizard.log_dir="$run" runtime.simulation_config.control_timestep_us=$CONTROL_US $STEPS_ARG $EXTRA_ARGS "scenes.$scene_key=[\"${SCENES[$name]}\"]" > "$OUT/$tag.sim.log" 2>&1
    local rc=$?
    stop_driver
    echo "=== $name on $backend: simulator exit $rc ($(date +%T)); video: $(ls "$run"/aggregate/videos/all/*.mp4 2>/dev/null | head -1) ==="
    return $rc
}

for name in "${NAMES[@]}"; do
    for backend in $BACKENDS; do
        drive "$backend" "$name"
    done
done

echo; echo "=== board time per plan ($MODEL) ==="
python3 - "$OUT" "$BACKENDS" "${NAMES[@]}" <<'EOF'
import re
import statistics
import sys
from pathlib import Path

out, backends, names = Path(sys.argv[1]), sys.argv[2].split(), sys.argv[3:]
for name in names:
    for backend in backends:
        log = out / f"{name}_{backend}.driver.log"
        lines = [l for l in log.read_text(errors="replace").splitlines() if l.startswith("[device] inference")] if log.exists() else []
        if not lines:
            continue
        total = [float(re.search(r"inference ([0-9.]+) s", l).group(1)) for l in lines]
        print(f"\n{name} on {backend}: {len(total)} plans")
        for i, l in enumerate(lines):
            print(f"  plan {i:3d}: {l[len('[device] inference '):]}")
        steady = total[4:] or total[1:] or total     # from the fifth plan the frame cache is in its steady state
        print(f"  first plan {total[0]:.2f} s | steady state (plans {len(total) - len(steady)}..{len(total) - 1}): "
              f"median {statistics.median(steady):.2f} s, min {min(steady):.2f}, max {max(steady):.2f}")
EOF

echo; echo "=== results (seed $SEED) ==="
"$ALPASIM/.venv/bin/python" - "$OUT" "${NAMES[@]}" <<'EOF'
import os
import sys
from pathlib import Path
import polars as pl

out, names = Path(sys.argv[1]), sys.argv[2:]
keys = ["collision_any", "offroad", "dist_traveled_m", "gt_dist_traveled_m", "dist_to_gt_trajectory", "min_distance_to_obstacle_m"]
for name in names:
    series = {}
    for backend in ("device", "cached", "host", "stock"):
        f = out / f"{name}_{backend}" / "aggregate" / "metrics_unprocessed.parquet"
        if f.exists():
            df = pl.read_parquet(f)
            series[backend] = {k: df.filter(pl.col("name") == k).sort("timestamps_us")["values"].to_list() for k in keys}
    if "device" not in series or len(series) < 2:
        for backend, v in series.items():
            print(f"\n{name} on {backend}: collisions {max(v['collision_any']):.0f}, off-road {max(v['offroad']):.0f}, "
                  f"closest obstacle {min(v['min_distance_to_obstacle_m']):.2f} m, travelled {v['dist_traveled_m'][-1]:.1f} m "
                  f"(recorded {v['gt_dist_traveled_m'][-1]:.1f} m), max sideways {max(v['dist_to_gt_trajectory']):.2f} m")
        if not series:
            print(f"{name}: no finished run")
        continue
    other = next(b for b in ("stock", "host", "cached") if b in series)
    d, h = series["device"], series[other]
    what = {"stock": "GPU (published model)", "host": "GPU (device-equivalent model)", "cached": "FPGA with the frame cache"}[other]
    col = "cache" if other == "cached" else "  GPU"
    print(f"\n{name}: FPGA vs {what}")
    print(f"  collisions {max(d['collision_any']):.0f} vs {max(h['collision_any']):.0f}, off-road {max(d['offroad']):.0f} vs {max(h['offroad']):.0f}, "
          f"closest obstacle {min(d['min_distance_to_obstacle_m']):.2f} vs {min(h['min_distance_to_obstacle_m']):.2f} m, "
          f"recorded drive {d['gt_dist_traveled_m'][-1]:.1f} m")
    print(f"   t (s) | sideways from recorded path (m): FPGA {col} | travelled (m): FPGA  {col}")
    n = min(len(d["dist_traveled_m"]), len(h["dist_traveled_m"]))
    for i in range(0, n, 4):
        print(f"   {i * float(os.environ.get('PLAN_DT', 0.5)):5.1f} | {d['dist_to_gt_trajectory'][i]:38.2f} {h['dist_to_gt_trajectory'][i]:5.2f} | "
              f"{d['dist_traveled_m'][i]:19.1f} {h['dist_traveled_m'][i]:6.1f}")
EOF
echo; echo "=== videos ==="
for name in "${NAMES[@]}"; do
    for backend in $BACKENDS; do
        v=$(ls "$OUT/${name}_$backend"/aggregate/videos/all/*.mp4 2>/dev/null | head -1)
        echo "  $name on $backend: ${v:-MISSING}"
    done
done
echo; echo "runs, logs and saved plans are under $OUT"
