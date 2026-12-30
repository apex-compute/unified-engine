#!/usr/bin/env python3
"""Live camera preview in a browser. Holds the cameras while running - stop it before recording.
   ./cameras.sh start|stop|status     ->  http://<pi-ip>:8080
"""
import os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2

CAMS = {"cam_a": os.environ["CAM_A"], "cam_b": os.environ["CAM_B"]}
W, H, FPS, PORT = 640, 480, 30, 8080

class Cam(threading.Thread):
    def __init__(self, name, path):
        super().__init__(daemon=True)
        self.name, self.path, self.jpg, self.fps, self.err = name, path, None, 0.0, None
        self.cond = threading.Condition()
    def run(self):
        while True:
            cap = cv2.VideoCapture(os.path.realpath(self.path), cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H); cap.set(cv2.CAP_PROP_FPS, FPS)
            if not cap.isOpened():
                self.err = "cannot open"; time.sleep(2); continue
            n, t0 = 0, time.time()
            while True:
                ok, frame = cap.read()
                if not ok:
                    self.err = "read failed"; break
                self.err = None
                n += 1
                if time.time() - t0 >= 1:
                    self.fps, n, t0 = n / (time.time() - t0), 0, time.time()
                cv2.putText(frame, f"{self.name}  {self.fps:.0f} fps", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                with self.cond:
                    self.jpg = buf.tobytes(); self.cond.notify_all()
            cap.release(); time.sleep(1)

cams = {n: Cam(n, p) for n, p in CAMS.items()}
PAGE = ("<html><body style=\"background:#111;color:#ddd;font-family:sans-serif\"><h3>SO-101 cameras</h3>"
        + "".join(f"<div style=\"display:inline-block;margin:6px\"><div>{n} &mdash; {os.path.basename(p)}</div><img src=\"/{n}.mjpg\" width=640></div>" for n, p in CAMS.items())
        + "</body></html>").encode()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        name = self.path.strip("/").split(".")[0]
        if self.path == "/":
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(PAGE)
        elif name in cams and self.path.endswith(".jpg"):
            jpg = cams[name].jpg
            if jpg is None:
                self.send_error(503, cams[name].err or "no frame yet"); return
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.end_headers(); self.wfile.write(jpg)
        elif name in cams and self.path.endswith(".mjpg"):
            self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
            cam = cams[name]
            try:
                while True:
                    with cam.cond:
                        if not cam.cond.wait(5): continue
                        jpg = cam.jpg
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

for c in cams.values(): c.start()
ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
