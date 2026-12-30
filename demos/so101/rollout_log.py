"""Run lerobot-rollout with a per-tick CSV log of actual position (state) vs commanded action.
Usage: python rollout_log.py <same args as lerobot-rollout>.  Log path: $ROLLOUT_LOG or logs/rollout_<ts>.csv
"""
import csv, os, sys, time
try: import live_view  # policy camera view on :8090 (VIEW=0 turns it off)
except Exception as _e: print("live_view off:", _e, file=sys.stderr)
from lerobot.robots.so_follower import so_follower as m

J = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
path = os.environ.get("ROLLOUT_LOG") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs",
                                                     time.strftime("rollout_%Y%m%d_%H%M%S.csv"))
os.makedirs(os.path.dirname(path), exist_ok=True)
_f = open(path, "w", newline="")
_w = csv.writer(_f)
_w.writerow(["t", "kind"] + J)
_t0 = time.monotonic()

def _row(kind, d):
    _w.writerow([f"{time.monotonic() - _t0:.3f}", kind] + [f"{d[j + '.pos']:.2f}" if j + ".pos" in d else "" for j in J])

_orig_obs, _orig_send = m.SOFollower.get_observation, m.SOFollower.send_action

def get_observation(self):
    obs = _orig_obs(self); _row("state", obs)
    _hist.append((time.monotonic() - _t0, {j: obs[j + ".pos"] for j in HOME if j + ".pos" in obs}))
    return obs

# ---- stall watchdog -------------------------------------------------------------------------
# ACT hovers at the pre-grasp pose and predicts "stay": action == state, forever. Every pick in the
# logs came from a fresh approach, so when the arm has not moved for STALL_S seconds with the
# gripper open, drive it back to the training start pose and hand control back to the policy.
STALL_S   = float(os.environ.get("STALL_S", "6"))      # 0 disables the watchdog
STALL_DEG = float(os.environ.get("STALL_DEG", "2.0"))  # max joint motion that still counts as "stalled"
HOME = {"shoulder_pan": 16.9, "shoulder_lift": -102.1, "elbow_flex": 95.6,
        "wrist_flex": 56.3, "wrist_roll": 6.5, "gripper": 42.6}          # same as reset_pose.py
HOME_STEP, HOME_TOL, HANDOFF_S = 1.5, 2.0, 3.0
# Training-data envelope (0.5-99.5 percentile of observation.state over datasets/ces-2). Outside it the
# policy is extrapolating; if the arm stays beyond ENVELOPE_MARGIN deg outside for ENVELOPE_S s, treat as a stall.
ENVELOPE = {"shoulder_pan": [-38.4, 64.6], "shoulder_lift": [-105.0, 82.9], "elbow_flex": [-92.8, 96.7], "wrist_flex": [-9.8, 96.9], "wrist_roll": [-12.4, 23.5], "gripper": [27.1, 51.3]}
ENVELOPE_MARGIN = float(os.environ.get("ENVELOPE_MARGIN", "2"))   # deg beyond the envelope before it counts
ENVELOPE_S = float(os.environ.get("ENVELOPE_S", "2"))             # 0 disables the envelope guard
_outside_since = None
_hist = []            # (t, {joint: pos}) recent observed states
_mode = "policy"      # policy | home | handoff
_pos = {}; _mode_t0 = 0.0; _homes = 0

def _outside(now):
    global _outside_since
    if ENVELOPE_S <= 0 or not _hist or _hist[-1][1]["gripper"] < 36: _outside_since = None; return False
    cur = _hist[-1][1]
    bad = [j for j, (lo, hi) in ENVELOPE.items() if j != "gripper" and j in cur and (cur[j] < lo - ENVELOPE_MARGIN or cur[j] > hi + ENVELOPE_MARGIN)]
    if not bad: _outside_since = None; return False
    if _outside_since is None: _outside_since = now
    if now - _outside_since >= ENVELOPE_S:
        print(f"rollout_log: outside training envelope on {bad} ({ {j: round(cur[j],1) for j in bad} })", file=sys.stderr)
        _outside_since = None; return True
    return False

def _stalled(now):
    if _outside(now): return True
    if STALL_S <= 0: return False
    while _hist and now - _hist[0][0] > STALL_S: _hist.pop(0)
    if not _hist or now - _hist[0][0] < STALL_S * 0.9: return False
    if _hist[-1][1]["gripper"] < 36: return False        # holding something: not a stall
    return all(max(h[1][j] for h in _hist) - min(h[1][j] for h in _hist) < STALL_DEG for j in HOME if j != "gripper")

def send_action(self, action):
    global _mode, _pos, _mode_t0, _homes
    now = time.monotonic() - _t0
    if _mode == "policy" and _stalled(now):
        _mode, _mode_t0, _homes = "home", now, _homes + 1
        _pos = dict(_hist[-1][1]); _hist.clear()
        print(f"rollout_log: STALL #{_homes} at t={now:.1f}s -> returning to start pose", file=sys.stderr)
        _w.writerow([f"{now:.3f}", "stall", f"home#{_homes}"])
    if _mode == "home":
        done = True
        for j, g in HOME.items():
            d = g - _pos[j]
            if abs(d) > HOME_TOL: done = False; _pos[j] += max(-HOME_STEP, min(HOME_STEP, d))
        action = {j + ".pos": v for j, v in _pos.items()}
        if done: _mode, _mode_t0 = "handoff", now
    elif _mode == "handoff":
        near = all(abs(action.get(j + ".pos", g) - g) < 10 for j, g in HOME.items() if j != "gripper")
        if near or now - _mode_t0 > HANDOFF_S:
            _mode = "policy"; _hist.clear()
            print(f"rollout_log: policy resumed at t={now:.1f}s ({'replanned' if near else 'timeout'})", file=sys.stderr)
        else:
            action = {j + ".pos": v for j, v in HOME.items()}
    _row("action" if _mode == "policy" else _mode, action); _f.flush()
    return _orig_send(self, action)

m.SOFollower.get_observation, m.SOFollower.send_action = get_observation, send_action

# Also log every received chunk: how many steps the server shipped, how many it allows to execute,
# the gripper trajectory's min, and the step index at which the gripper first goes below CLOSE_LEVEL.
from lerobot.inference import execution as _ex
CLOSE_LEVEL = 36.0
_cls = _ex.ChunkRuntime
_orig_accept = _cls.accept

def accept(self, request, chunk, *, task_version):
    ok = _orig_accept(self, request, chunk, task_version=task_version)
    try:
        a = chunk.canonical_actions
        g = a[:, 5].tolist()
        below = [i for i, v in enumerate(g) if v < CLOSE_LEVEL]
        _w.writerow([f"{time.monotonic() - _t0:.3f}", "chunk", f"n={len(g)}", f"exec={chunk.execution_steps}",
                     f"grip_min={min(g):.1f}", f"grip_first={g[0]:.1f}", f"grip_last={g[-1]:.1f}",
                     f"close_at_step={below[0] if below else -1}", f"accepted={int(ok)}"])
        _f.flush()
    except Exception as e:  # never let logging break the run
        print(f"rollout_log: chunk log failed: {e}", file=sys.stderr)
    return ok
_cls.accept = accept

# ---- fixed replan period ---------------------------------------------------------------------
# The client only has a playback floor (refill_seconds). REPLAN_S makes it request a new chunk every
# REPLAN_S seconds regardless of queue depth (aligned merge then replaces the queued future). The floor
# still works as a starvation fallback. Set REPLAN_S=0 to use the floor only.
REPLAN_S = float(os.environ.get("REPLAN_S", "0"))
if REPLAN_S > 0:
    _orig_should, _orig_begin = _cls.should_request, _cls.begin
    _last_begin = [None]

    def begin(self, observation):
        req = _orig_begin(self, observation)
        if req is not None: _last_begin[0] = time.monotonic()
        return req

    def should_request(self, *, task_version=None):
        if _orig_should(self, task_version=task_version): return True
        if self.failure or not self.active or self.held or self.pending is not None: return False
        if self.chunk_merge != "aligned": return False
        return _last_begin[0] is None or time.monotonic() - _last_begin[0] >= REPLAN_S

    _cls.should_request, _cls.begin = should_request, begin
    print(f"rollout_log: forcing a replan every {REPLAN_S:.2f}s", file=sys.stderr)

print(f"rollout_log: writing {path}", file=sys.stderr)

from lerobot.scripts.lerobot_rollout import main
sys.exit(main())
