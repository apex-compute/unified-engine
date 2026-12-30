"""Summarise a rollout_log CSV: per second, actual position, commanded action, and the gap, per joint.
Usage: python analyze_log.py logs/rollout_x.csv [--from SEC] [--to SEC] [--every SEC]"""
import csv, sys, argparse
ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--from", dest="t0", type=float, default=0)
ap.add_argument("--to", type=float, default=1e9); ap.add_argument("--every", type=float, default=1.0); a = ap.parse_args()
J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
rows = list(csv.DictReader(open(a.csv)))
state = act = None; nxt = a.t0; last_s = last_a = None
print(f"{'t':>6s} {'joint':14s} {'state':>8s} {'action':>8s} {'gap':>7s} {'dstate/s':>9s} {'daction/s':>9s}")
for r in rows:
    t = float(r["t"])
    if t < a.t0 or t > a.to: continue
    if r["kind"] == "state": state = (t, {j: float(r[j]) for j in J if r[j]})
    else: act = (t, {j: float(r[j]) for j in J if r[j]})
    if state and act and t >= nxt:
        for j in J:
            s, c = state[1].get(j), act[1].get(j)
            if s is None or c is None: continue
            ds = (s - last_s[1][j]) / (state[0] - last_s[0]) if last_s and state[0] > last_s[0] else 0
            da = (c - last_a[1][j]) / (act[0] - last_a[0]) if last_a and act[0] > last_a[0] else 0
            print(f"{t:6.1f} {j:14s} {s:8.2f} {c:8.2f} {c - s:7.2f} {ds:9.2f} {da:9.2f}")
        print(); last_s, last_a = state, act; nxt = t + a.every
