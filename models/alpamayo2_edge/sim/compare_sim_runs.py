"""Compare two AlpaSim run directories (e.g. the same scene driven on two machines).

    ~/alpasim/.venv/bin/python models/alpamayo2_edge/sim/compare_sim_runs.py RUN_A RUN_B

RUN_x is one scene's run dir, e.g. ~/alpasim/apex_closed_loop/turn_host (the one holding
wizard-config.yaml, docker-compose.yaml, controller/, aggregate/). Copy the other machine's dir over.

Prints, in order of where a difference would come from:
  1. software: container images, scene asset, driver plugin settings
  2. every config value that differs (run-specific ids, paths, ports and times ignored)
  3. the drive itself: ego speed / yaw rate / steering per second from the controller log,
     and the first time step at which the two ego paths split
  4. the metric timelines (collision, distance to the logged path, distance travelled)
"""
import re
import sys
from pathlib import Path

import polars as pl
import yaml

IGNORE = re.compile(r"uuid|run_name|run_time|run_dir|run_user|log_dir|_dir$|path|port|address|host|hostname|"
                    r"container_name|timestamp|slurm|user_id|cache|volumes", re.I)


def flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{pre}.{k}" if pre else str(k)))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flat(v, f"{pre}[{i}]"))
    else:
        out[pre] = d
    return out


def load_yaml(p):
    try:
        return yaml.safe_load(p.read_text()) or {}
    except Exception as e:  # some files hold hydra interpolations / tags
        return {"_unreadable": str(e)}


def configs(run):
    return {p.name: flat(load_yaml(p)) for p in sorted(run.glob("*.yaml"))}


def section(t):
    print(f"\n=== {t} ===")


def diff_configs(a, b):
    ca, cb = configs(a), configs(b)
    for name in sorted(set(ca) | set(cb)):
        if name not in ca or name not in cb:
            print(f"  {name}: only in {'A' if name in ca else 'B'}")
            continue
        fa, fb = ca[name], cb[name]
        rows = []
        for k in sorted(set(fa) | set(fb)):
            if IGNORE.search(k):
                continue
            va, vb = fa.get(k, "<missing>"), fb.get(k, "<missing>")
            if str(va) != str(vb):
                rows.append((k, va, vb))
        if rows:
            print(f"  {name}: {len(rows)} differences")
            for k, va, vb in rows:
                print(f"    {k}\n      A: {str(va)[:150]}\n      B: {str(vb)[:150]}")
        else:
            print(f"  {name}: same")


def software(run):
    out = {}
    dc = run / "docker-compose.yaml"
    if dc.exists():
        for svc, spec in (load_yaml(dc).get("services") or {}).items():
            out[f"image {svc}"] = spec.get("image")
    for k, v in flat(load_yaml(run / "wizard-config.yaml")).items():
        if re.search(r"usdz|scene|clip|artifact|version|nre|image", k, re.I) and not IGNORE.search(k):
            out[k] = v
    for k, v in flat(load_yaml(run / "driver-config.yaml")).items():
        if not IGNORE.search(k):
            out[f"driver {k}"] = v
    return out


def controller(run):
    f = next((run / "controller").glob("*.csv"), None)
    if f is None:
        return None
    df = pl.read_csv(f)
    return df.with_columns(t=(pl.col("timestamp_us") - pl.col("timestamp_us").min()) / 1e6,
                           speed=(pl.col("vx") ** 2 + pl.col("vy") ** 2).sqrt())


def metrics(run):
    f = run / "aggregate" / "metrics_unprocessed.parquet"
    if not f.exists():
        return None, {}
    df = pl.read_parquet(f)
    t0 = df["timestamps_us"].min()
    get = lambda k: df.filter(pl.col("name") == k).sort("timestamps_us")
    c = get("collision_any")
    ts = [(x - t0) / 1e6 for x in c["timestamps_us"].to_list()]
    keys = ["collision_any", "offroad", "wrong_lane", "dist_to_gt_trajectory", "min_distance_to_obstacle_m", "dist_traveled_m"]
    return ts, {k: get(k)["values"].to_list() for k in keys}


def main(a, b):
    a, b = Path(a).expanduser(), Path(b).expanduser()
    print(f"A = {a}\nB = {b}")

    section("1. software (images, scene, driver)")
    sa, sb = software(a), software(b)
    for k in sorted(set(sa) | set(sb)):
        va, vb = sa.get(k, "<missing>"), sb.get(k, "<missing>")
        if str(va) != str(vb):
            print(f"  !! {k}\n      A: {va}\n      B: {vb}")
        elif k.startswith("image ") or "scene_ids" in k:
            print(f"     {k}: {va}")
    print("  (also compare by hand: `git -C ~/alpasim rev-parse HEAD`, `docker image inspect --format '{{.Id}}' <image>`,\n"
          "   the scene .usdz checksum, nvidia-smi driver, and the driver env: A2E_MODEL / A2E_HOST_EQUIV / weights path)")

    section("2. configs")
    diff_configs(a, b)

    section("3. the drive (controller log)")
    ca, cb = controller(a), controller(b)
    if ca is None or cb is None:
        print("  controller csv missing in", "A" if ca is None else "B")
    else:
        print(f"  {'t s':>5} | {'speed A':>7} {'B':>6} | {'yaw rate A':>10} {'B':>6} | {'steer A':>7} {'B':>6} | {'pos gap m':>9}")
        n = min(len(ca), len(cb))
        split = None
        for i in range(n):
            ra, rb = ca.row(i, named=True), cb.row(i, named=True)
            gap = ((ra["x"] - rb["x"]) ** 2 + (ra["y"] - rb["y"]) ** 2) ** 0.5
            if split is None and gap > 0.1:
                split = ra["t"]
            if i % 10 == 0:
                print(f"  {ra['t']:5.1f} | {ra['speed']:7.2f} {rb['speed']:6.2f} | {ra['wz']:10.3f} {rb['wz']:6.3f} | "
                      f"{ra['u_steering_angle']:7.3f} {rb['u_steering_angle']:6.3f} | {gap:9.2f}")
        print(f"  ego paths first differ by > 0.1 m at t = {split} s" if split is not None else "  ego paths never differ by > 0.1 m")
        print("  if they split before the first model plan takes over (~2 s), the sim side differs (physics, controller,\n"
              "  scene); if after, look at what the model saw (renderer images) or the driver")

    section("4. metrics")
    for name, run in (("A", a), ("B", b)):
        ts, v = metrics(run)
        if ts is None:
            print(f"  {name}: no metrics")
            continue
        first = lambda k: next((round(ts[i], 1) for i, x in enumerate(v[k]) if x and x > 0), None)
        print(f"  {name}: collision {first('collision_any')} s, off-road {first('offroad')} s, wrong lane {first('wrong_lane')} s, "
              f"max off logged path {max(v['dist_to_gt_trajectory']):.2f} m, travelled {v['dist_traveled_m'][-1]:.1f} m")
        print(f"     off logged path: " + " ".join(f"{x:4.1f}" for x in v["dist_to_gt_trajectory"][::4]))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
