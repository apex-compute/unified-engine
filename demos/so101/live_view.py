"""Live view of what the policy sees, served from the process that already holds the cameras.

Imported by rollout_log.py (rollouts) and record_selfreset.py (recording). It never opens a camera:
it wraps SOFollower.get_observation and keeps the last frames the run itself read.

  http://<pi>:8090/            page: top (with demo-coverage overlay) + wrist, both at model size
  /top.mjpg  /wrist.mjpg       streams (?overlay=0 to hide the overlay, ?full=1 for the raw 640x480)
  /top.jpg   /wrist.jpg        single frames

VIEW=0 turns it off. VIEW_PORT changes the port. Any error here is printed and ignored, never raised.
robot_ui.py runs rollouts with VIEW_HTTP=0 VIEW_SHM=1: no web server in the rollout; instead a background
thread drops the full camera frames (640x480 RGB) into /dev/shm/so101_view_<cam>.npy at camera rate
(atomic rename), and the UI process does all the encoding.
Overlay (coverage_top.png): green = 8+ demos had the lid within 3 cm, yellow = 1-7, uncoloured = none;
white dots = old demos, blue dots = the far/wide demos (ces-2 62-85).
"""
import os, sys, threading, time

PORT = int(os.environ.get("VIEW_PORT", "8090"))
MODEL_W, MODEL_H, SCALE, FPS = 256, 192, 2, 10        # x14 input: 640x480 fitted into 256x192
HERE = os.path.dirname(os.path.abspath(__file__))
_frames, _t, _mode = {}, [0.0], [os.environ.get("VIEW_MODE", "run")]
_lock = threading.Condition()


def _log(msg): print(f"live_view: {msg}", file=sys.stderr, flush=True)


def _hook():
    from lerobot.robots.so_follower import so_follower as m
    orig = m.SOFollower.get_observation

    def get_observation(self, *a, **k):
        obs = orig(self, *a, **k)
        try:
            got = {c: obs[c] for c in ("top", "wrist") if c in obs}
            if got:
                with _lock: _frames.update(got); _t[0] = time.monotonic(); _lock.notify_all()
        except Exception:
            pass
        return obs
    m.SOFollower.get_observation = get_observation


_R = {}


def _setup():
    """Load the overlay once; shared by the in-run server and robot_ui.py."""
    if _R: return _R
    import cv2, numpy as np
    W, H = MODEL_W * SCALE, MODEL_H * SCALE
    ov = cv2.imread(os.path.join(HERE, "coverage_top.png"), cv2.IMREAD_UNCHANGED)
    if ov is not None:
        ovs = cv2.resize(ov, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        _R.update(ov_rgb=ovs[..., :3], ov_a=ovs[..., 3:] / 255.0, ovf_rgb=ov.astype(np.float32)[..., :3], ovf_a=ov.astype(np.float32)[..., 3:] / 255.0)
    blank = np.full((H, W, 3), 22, np.uint8); cv2.putText(blank, "waiting for frames", (20, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)
    _R.update(W=W, H=H, blank=blank, cv2=cv2, np=np); return _R


def set_frames(d):
    """Feed frames from outside a run (robot_ui.py's idle preview). d: {"top"|"wrist": RGB uint8 array}."""
    with _lock: _frames.update(d); _t[0] = time.monotonic(); _lock.notify_all()


def render(cam, overlay=True, full=False):
    R = _setup(); cv2, np = R["cv2"], R["np"]
    with _lock: f = _frames.get(cam); age = time.monotonic() - _t[0]
    if f is None: return R["blank"]
    img = cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR)
    if full:
        if overlay and cam == "top" and "ovf_a" in R and img.shape[:2] == R["ovf_a"].shape[:2]:
            img = (img * (1 - R["ovf_a"]) + R["ovf_rgb"] * R["ovf_a"]).astype(np.uint8)
    else:   # exactly what the model gets, blown up for the eye
        img = cv2.resize(cv2.resize(img, (MODEL_W, MODEL_H), interpolation=cv2.INTER_AREA), (R["W"], R["H"]), interpolation=cv2.INTER_LINEAR)
        if overlay and cam == "top" and "ov_a" in R:
            img = (img * (1 - R["ov_a"]) + R["ov_rgb"] * R["ov_a"]).astype(np.uint8)
    if age > 1.5:
        img = img.copy(); cv2.putText(img, f"stale {age:.0f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img


def jpg(img):
    R = _setup(); return R["cv2"].imencode(".jpg", img, [R["cv2"].IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def _serve():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    _setup()

    PAGE = """<!doctype html><html><head><meta charset=utf-8><title>SO-101 policy view</title><style>
body{background:#111;color:#ddd;font-family:sans-serif;margin:12px} .c{display:inline-block;margin:6px;vertical-align:top}
img{border:1px solid #333;max-width:100%} small{color:#999} label{margin-left:12px}</style></head><body>
<b>What the policy sees</b> <small>(256x192 per camera, shown 2x)</small>
<label><input type=checkbox id=ov checked> demo coverage</label><label><input type=checkbox id=full> full 640x480</label>
<div><div class=c><div>top</div><img id=top></div><div class=c><div>wrist</div><img id=wrist></div></div>
<small><span style="color:#5c5">green</span> = 8+ demos grabbed a lid within 3 cm,
<span style="color:#ec4">yellow</span> = 1-7, uncoloured = never. Dots: white = old demos, blue = far/wide demos.</small>
<script>function s(){const o=ov.checked?1:0,f=full.checked?1:0;
top.src='/top.mjpg?overlay='+o+'&full='+f;wrist.src='/wrist.mjpg?full='+f}ov.onchange=full.onchange=s;s()</script></body></html>"""

    class Hd(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_GET(self):
            path, _, q = self.path.partition("?")
            q = dict(p.split("=", 1) for p in q.split("&") if "=" in p)
            overlay, full = q.get("overlay", "1") != "0", q.get("full", "0") == "1"
            try:
                if path in ("/", "/index.html"):
                    b = PAGE.encode(); self.send_response(200); self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
                elif path in ("/top.jpg", "/wrist.jpg"):
                    b = jpg(render(path[1:-4], overlay, full)); self.send_response(200); self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
                elif path in ("/top.mjpg", "/wrist.mjpg"):
                    cam = path[1:-5]; self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.send_header("Cache-Control", "no-cache"); self.end_headers()
                    while True:
                        b = jpg(render(cam, overlay, full))
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b + b"\r\n")
                        with _lock: _lock.wait(1.0)
                        time.sleep(1.0 / FPS)
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass

    class Srv(ThreadingHTTPServer):
        daemon_threads = True; allow_reuse_address = True
    try:
        srv = Srv(("0.0.0.0", PORT), Hd)
    except OSError as e:
        _log(f"port {PORT} busy ({e}); view disabled for this run"); return
    _log(f"policy view at http://0.0.0.0:{PORT}/  (VIEW=0 to turn off)")
    srv.serve_forever()


SHM_DIR, SHM_HZ = "/dev/shm", 20.0     # = camera rate: every new frame, as soon as it arrives
_STOP = threading.Event()


def shm_path(cam): return os.path.join(SHM_DIR, f"so101_view_{cam}.npy")


def _shm_writer():
    """Latest frames -> /dev/shm at SHM_HZ, model size. Runs beside the control loop; cv2 releases the GIL."""
    import cv2, numpy as np
    last, wrote = 0.0, 0.0
    while not _STOP.is_set():
        with _lock:
            if _t[0] == last: _lock.wait(1.0)       # sleep until the run reads a new frame
            t = _t[0]; fr = dict(_frames)
        if t == last: continue
        gap = 1.0 / SHM_HZ - (time.monotonic() - wrote)
        if gap > 0: time.sleep(gap)                 # cap only; no fixed sleep after each write
        last, wrote = t, time.monotonic()
        for cam, f in fr.items():
            try:
                tmp = shm_path(cam) + ".tmp"
                with open(tmp, "wb") as fh: np.save(fh, np.asarray(f))     # full res; the UI process encodes
                os.replace(tmp, shm_path(cam))
            except Exception as e:
                _log(f"shm write failed: {e}"); time.sleep(1)


if os.environ.get("VIEW", "1") != "0":
    try:
        _hook()
        if os.environ.get("VIEW_SHM", "0") == "1":
            import atexit
            _w = threading.Thread(target=_shm_writer, daemon=True, name="live_view_shm"); _w.start()
            atexit.register(lambda: (_STOP.set(), _w.join(1.0)))   # finish the current write before the interpreter exits
        if os.environ.get("VIEW_HTTP", "1") != "0": threading.Thread(target=_serve, daemon=True, name="live_view").start()
    except Exception as e:
        _log(f"disabled: {e}")
