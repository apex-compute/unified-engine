#!/usr/bin/env python3
"""One browser UI for running the policy on this Pi: FPGA server, cameras, start / stop / reset.

    ~/so101/robot_ui.sh                 ->  http://<pi>:8088   (VS Code: forward port 8088)
    UI_PORT=8099 MODEL=x14_far ~/so101/robot_ui.sh

What it does (nothing here moves the arm except the Start and Reset buttons):
  * starts ./serve_fpga.sh <MODEL> and follows its log: launching -> board up -> ready
  * shows both cameras at full 640x480. Idle: this process holds the cameras.
    Start: it lets go of them and ./rollout.sh local takes over; the rollout's live_view.py then drops its
    frames into /dev/shm (VIEW_SHM=1, no web server inside the rollout). One encoder thread here turns the
    latest frames into JPEGs; every browser gets the same cached JPEG, or 204 when there is no fresh frame.
  * Start  = ./rollout.sh local (reset pose first, then the policy, until Stop)
    Stop   = Ctrl-C to the rollout (same as pressing it in a terminal), then SIGTERM if it hangs
    Reset  = reset_pose.py (only while no rollout runs)
Ctrl-C here stops the rollout, then the server.
"""
import glob, json, os, re, signal, subprocess, sys, threading, time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# the browser gets the full 640x480 camera frames (the policy gets them shrunk to 256x192 on the FPGA side)
FRESH_S = 1.0                                              # older frames are not served (the page dims instead)
SHM = {c: f"/dev/shm/so101_view_{c}.npy" for c in ("top", "wrist")}   # written by live_view.py in the rollout

PORT = int(os.environ.get("UI_PORT", "8088"))
ENGINE = os.path.expanduser("~/Desktop/unified-engine/models")
LOCK = threading.RLock()
LOG = deque(maxlen=400)
S = {
    "model": os.environ.get("MODEL", "smolvla2"), "models": [],
    "server": {"state": "stopped", "since": time.time(), "msg": "", "ms": None},
    "run": {"state": "idle", "since": time.time(), "msg": "", "stalls": 0, "runs": 0},
    "cams": {"owner": "none", "fps": 0.0},
    "blend": None,        # weight of each new chunk in the EMA blend (rollout.sh BLEND_W); set at start from rollout.sh
}


def log(src, text):
    text = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text).rstrip()
    if not text: return
    with LOCK: LOG.append([time.time(), src, text])


def set_state(part, state, msg=None):
    with LOCK:
        if S[part]["state"] != state: S[part]["since"] = time.time()
        S[part]["state"] = state
        if msg is not None: S[part]["msg"] = msg


def default_blend():
    """The local-mode BLEND_W default in rollout.sh (first BLEND_W=${BLEND_W:-x} line = the `local` block)."""
    try:
        m = re.search(r"BLEND_W=\$\{BLEND_W:-([0-9.]+)\}", open(os.path.join(HERE, "rollout.sh")).read())
        return float(m.group(1)) if m else 0.2
    except OSError: return 0.2


# display name -> compiled model folder under ENGINE (serve_fpga.sh resolves the same names)
MODELS = {"smolvla2": "x14_all", "pi0.5": "x88_lid"}


def models():
    try: return [m for m, d in MODELS.items() if glob.glob(os.path.join(ENGINE, d, "x*_lid_bin"))]
    except OSError: return []


def model_ms(m):
    try:
        t = open(os.path.join(HERE, "logs", f"compile_{MODELS.get(m, m)}.log")).read()
        r = re.findall(r"([\d.]+) ms per decision on (\d+) engine", t); return f"{r[-1][0]} ms on {r[-1][1]} engines" if r else None
    except OSError: return None


# ------------------------------------------------------------------ processes
class Proc:
    def __init__(self, name, argv, env=None, on_line=None, on_exit=None):
        self.name, self.on_line, self.on_exit = name, on_line, on_exit
        e = dict(os.environ); e.update(env or {})
        self.p = subprocess.Popen(argv, cwd=HERE, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  start_new_session=True, bufsize=1, text=True, errors="replace")
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            for part in line.replace("\r", "\n").split("\n"):
                if part.strip():
                    log(self.name, part)
                    if self.on_line: self.on_line(part)
        rc = self.p.wait(); log(self.name, f"[exited with status {rc}]")
        if self.on_exit: self.on_exit(rc)

    def alive(self): return self.p.poll() is None

    def signal(self, sig):
        try: os.killpg(self.p.pid, sig)
        except ProcessLookupError: pass

    def stop(self, grace=10.0):
        """Ctrl-C first (lets lerobot shut down cleanly), then SIGTERM, then SIGKILL."""
        for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
            if not self.alive(): return
            self.signal(sig); t = time.time()
            while self.alive() and time.time() - t < wait: time.sleep(0.1)


P = {"server": None, "run": None, "reset": None}


def server_line(l):
    if "bringing up board" in l: set_state("server", "board", "bringing up the FPGA")
    elif "board ready" in l: set_state("server", "warming", "board up, warming up")
    elif "Policy server ready" in l: set_state("server", "ready", "waiting for the robot")
    elif re.search(r"Traceback|Error|!!", l): set_state("server", "error", l.strip()[:160])
    elif "client" in l.lower() and "connect" in l.lower() and S["server"]["state"] == "ready": S["server"]["msg"] = l.strip()[-120:]


def server_exit(rc):
    with LOCK:
        if S["server"]["state"] != "stopping" and rc != 0: set_state("server", "error", S["server"]["msg"] or f"exited ({rc})")
        else: set_state("server", "stopped", "")


def start_server():
    with LOCK:
        if P["server"] and P["server"].alive(): return
        m = S["model"]; S["server"]["ms"] = model_ms(m)
        set_state("server", "launching", f"starting {m}")
    log("ui", f"starting FPGA server: {m}")
    P["server"] = Proc("server", ["./serve_fpga.sh", m], on_line=server_line, on_exit=server_exit)


def stop_server():
    s = P["server"]
    if s and s.alive():
        set_state("server", "stopping", "stopping"); s.stop(10.0)
    set_state("server", "stopped", "")


def run_line(l):
    if "resetting pose" in l: set_state("run", "resetting", "moving to the start pose")
    elif "rollout_log: writing" in l or "forcing a replan" in l: set_state("run", "running", "policy in control")
    elif "STALL" in l:
        with LOCK: S["run"]["stalls"] += 1; S["run"]["msg"] = "stalled - returning to start pose"
    elif "policy resumed" in l: S["run"]["msg"] = "policy in control"
    elif re.search(r"Traceback|!!|Error", l): S["run"]["msg"] = l.strip()[:160]


def run_exit(rc):
    set_state("run", "idle", "" if rc in (0, -2, 130) else f"rollout ended with status {rc}")
    with LOCK: S["cams"]["owner"] = "none"
    threading.Timer(1.0, PREVIEW.resume).start()


def start_run():
    with LOCK:
        if S["server"]["state"] != "ready": return "the policy server is not ready"
        if S["run"]["state"] != "idle": return "already running"
        if P["reset"] and P["reset"].alive(): return "reset in progress"
        set_state("run", "starting", "handing the cameras to the rollout"); S["run"]["stalls"] = 0; S["run"]["runs"] += 1
    PREVIEW.pause()
    for f in SHM.values():
        try: os.remove(f)
        except OSError: pass
    with LOCK: S["cams"]["owner"] = "rollout"
    log("ui", "START: ./rollout.sh local")
    log("ui", f"blend weight {S['blend']}")
    P["run"] = Proc("rollout", ["./rollout.sh", "local"], env={"VIEW_HTTP": "0", "VIEW_SHM": "1", "BLEND_W": f"{S['blend']:g}"}, on_line=run_line, on_exit=run_exit)


def stop_run():
    r = P["run"]
    if r and r.alive():
        set_state("run", "stopping", "stopping"); log("ui", "STOP")
        threading.Thread(target=r.stop, args=(8.0,), daemon=True).start()
    rs = P["reset"]
    if rs and rs.alive(): log("ui", "STOP reset"); threading.Thread(target=rs.stop, args=(3.0,), daemon=True).start()


def reset_pose():
    with LOCK:
        if S["run"]["state"] != "idle": return "stop the rollout first"
        if P["reset"] and P["reset"].alive(): return "already resetting"
        set_state("run", "resetting", "moving to the start pose")
    log("ui", "RESET pose")
    P["reset"] = Proc("reset", ["python", "reset_pose.py"], on_exit=lambda rc: set_state("run", "idle", "" if rc == 0 else f"reset ended with status {rc}"))


# ------------------------------------------------------------------ cameras
class Hub:
    """Latest model-size frame per camera (from the preview or the rollout) + its cached JPEG."""
    def __init__(self):
        self.cv = threading.Condition(); self.raw = {}; self.jpg = {}

    def put(self, cam, rgb_small, t=None):
        with self.cv: self.raw[cam] = (rgb_small, t or time.time()); self.cv.notify_all()

    def get(self, cam, after=0.0, wait=1.0):
        """Newest (jpeg bytes, frame time) newer than `after`, waiting up to `wait` s for it (long poll), or (None, None)."""
        end = time.time() + wait
        with self.cv:
            while True:
                j = self.jpg.get(cam)
                if j and j[1] > after: return j
                left = end - time.time()
                if left <= 0: return (None, None)
                self.cv.wait(left)

    def encoder(self):
        """One thread encodes for every viewer: at most ~15 JPEGs per camera per second, only for new frames."""
        done = {}
        while True:
            with self.cv:
                todo = {c: v for c, v in self.raw.items() if done.get(c) != v[1]}
                if not todo: self.cv.wait(0.5); continue    # woken by put(): encode right away
            for cam, (f, t) in todo.items():
                try:
                    b = cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
                    with self.cv: self.jpg[cam] = (b, t); self.cv.notify_all()
                    done[cam] = t
                except Exception as e:
                    log("ui", f"encode {cam}: {e}"); done[cam] = t

    def shm_reader(self):
        """While the rollout holds the cameras, pick up what its live_view drops into /dev/shm."""
        seen = {}
        while True:
            time.sleep(0.01)                            # stat() twice per 10 ms: cheap, adds <= 10 ms
            if S["cams"]["owner"] != "rollout": continue
            n = 0
            for cam, f in SHM.items():
                try:
                    m = os.stat(f).st_mtime
                    if seen.get(cam) == m: continue
                    self.put(cam, np.load(f), m); seen[cam] = m; n += 1
                except (OSError, ValueError, EOFError):
                    pass
            if n: S["cams"]["fps"] = 20.0


HUB = Hub()


class Preview(threading.Thread):
    """Holds the cameras while no rollout runs and feeds the hub."""
    def __init__(self):
        super().__init__(daemon=True); self.want = threading.Event(); self.want.set(); self.released = threading.Event()

    def pause(self, timeout=4.0):
        self.want.clear(); self.released.wait(timeout)

    def resume(self): self.released.clear(); self.want.set()

    def run(self):
        paths = {"top": os.environ.get("CAM_B"), "wrist": os.environ.get("CAM_A")}
        while True:
            if not self.want.is_set():
                self.released.set(); time.sleep(0.1); continue
            self.released.clear(); caps = {}
            for k, p in paths.items():
                c = cv2.VideoCapture(os.path.realpath(p), cv2.CAP_V4L2)
                c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); c.set(cv2.CAP_PROP_FRAME_WIDTH, 640); c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480); c.set(cv2.CAP_PROP_FPS, 20)
                caps[k] = c
            if not all(c.isOpened() for c in caps.values()):
                for c in caps.values(): c.release()
                log("ui", "cameras busy or missing - retrying"); time.sleep(2); continue
            with LOCK: S["cams"]["owner"] = "preview"
            n, t0 = 0, time.time()
            while self.want.is_set():
                got = False
                for k, c in caps.items():
                    ok, f = c.read()
                    if ok: HUB.put(k, cv2.cvtColor(f, cv2.COLOR_BGR2RGB)); got = True
                if got: n += 1
                else: time.sleep(0.05)
                if time.time() - t0 > 1: S["cams"]["fps"], n, t0 = round(n / (time.time() - t0), 1), 0, time.time()
            for c in caps.values(): c.release()
            with LOCK: S["cams"]["owner"] = "none"
            self.released.set()


PREVIEW = Preview()


# ------------------------------------------------------------------ http
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, body, ctype, code=200):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        path, _, q = self.path.partition("?"); q = dict(p.split("=", 1) for p in q.split("&") if "=" in p)
        try:
            if path in ("/", "/index.html"):
                self._send(open(os.path.join(HERE, "robot_ui.html"), "rb").read(), "text/html; charset=utf-8")
            elif path == "/state":
                since = float(q.get("log", 0))
                with LOCK:
                    S["models"] = models(); now = time.time()
                    body = json.dumps({**S, "now": now, "log": [l for l in LOG if l[0] > since][-200:]})
                self._send(body.encode(), "application/json")
            elif path in ("/cam/top.jpg", "/cam/wrist.jpg"):
                # long poll: answer as soon as there is a frame newer than ?after=, else 204 after 1 s
                b, t = HUB.get(path[5:-4], float(q.get("after", 0)), 1.0)
                if b is None or time.time() - t > FRESH_S:   # no fresh frame: the page dims the last one
                    self.send_response(204); self.send_header("Cache-Control", "no-store"); self.end_headers()
                else:
                    self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Frame-T", repr(t)); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            else:
                self._send(b"not found", "text/plain", 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:                 # never die silently: say why a camera request ended
            log("ui", f"{path}: {type(e).__name__}: {e}")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0); data = json.loads(self.rfile.read(n) or b"{}")
        err = None
        if self.path == "/api/start": err = start_run()
        elif self.path == "/api/stop": stop_run()
        elif self.path == "/api/reset": err = reset_pose()
        elif self.path == "/api/server/restart":
            if S["run"]["state"] != "idle": err = "stop the rollout first"
            else: threading.Thread(target=lambda: (stop_server(), start_server()), daemon=True).start()
        elif self.path == "/api/blend":
            try: v = round(float(data.get("value")), 3)
            except (TypeError, ValueError): v = -1
            if not 0.01 <= v <= 1.0: err = "blend must be between 0.01 and 1"
            elif S["run"]["state"] != "idle": err = "stop the rollout first (it applies on the next Start)"
            else:
                with LOCK: S["blend"] = v
                log("ui", f"blend weight set to {v:g} (next Start)")
        elif self.path == "/api/model":
            m = str(data.get("model", ""))
            if m not in models(): err = f"no compiled model {m!r}"
            elif S["run"]["state"] != "idle": err = "stop the rollout first"
            else:
                with LOCK: S["model"] = m
                threading.Thread(target=lambda: (stop_server(), start_server()), daemon=True).start()
        else:
            return self._send(b'{"error":"not found"}', "application/json", 404)
        self._send(json.dumps({"ok": err is None, "error": err}).encode(), "application/json", 200 if err is None else 409)


_DOWN = threading.Event()


def shutdown(*_):
    if _DOWN.is_set(): return             # second Ctrl-C / SIGTERM while already stopping
    _DOWN.set(); log("ui", "shutting down")
    try: os.write(1, b"\nrobot_ui: stopping rollout and server ...\n")
    except OSError: pass
    for k in ("run", "reset"):
        if P[k] and P[k].alive(): P[k].stop(8.0)
    stop_server(); os._exit(0)


def main():
    if S["model"] not in models():
        sys.exit(f"!! no compiled bins for model {S['model']!r}; available: {models()}")
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), H); srv.daemon_threads = True
    signal.signal(signal.SIGINT, shutdown); signal.signal(signal.SIGTERM, shutdown)
    for t in (HUB.encoder, HUB.shm_reader): threading.Thread(target=t, daemon=True).start()
    S["blend"] = float(os.environ.get("UI_BLEND", "0.255"))   # best on the arm so far (2026-12-18); rollout.sh alone keeps 0.2
    PREVIEW.start(); start_server()
    print(f"\n  robot UI:  http://127.0.0.1:{PORT}   (VS Code: forward port {PORT})\n  model {S['model']}  -  Ctrl-C here stops everything\n", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
