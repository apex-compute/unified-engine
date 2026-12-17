"""Two AlpaSim runs of the same scene side by side in one 1920x1080 video (left run | right run).

    ~/alpasim/.venv/bin/python models/alpamayo2_edge/sim/side_by_side_video.py \
        ~/alpasim/apex_closed_loop_10hz/bc2218_cached "Apex FPGA" "8 engines" \
        ~/alpasim/apex_closed_loop_10hz/bc2218_host   "NVIDIA CUDA" "RTX 5070" \
        out.mp4

Each half (958 x 1080):
    header      device name, sim time, compute time of the plan in use
    main view   front wide camera with the planned (green) and logged (red) paths, from AlpaSim's video
    nav banner  the navigation command the model was given for that plan ("Turn right in 29m")
    bottom      bird's-eye map (AlpaSim's) | the other five cameras + live metrics

Sources per run dir: rollout.asl (camera frames, per-plan nav text in the driver's reasoning text),
aggregate/videos (AlpaSim's BEV / overlay video), aggregate/metrics_unprocessed.parquet, and
<run dir>.driver.log next to it (board / GPU time per plan), and <run dir>.gt_snr.json if gt_snr.py
wrote one (per-plan SNR of the board vs the GPU on the same inputs: the "GT SNR" row).
Stats tile: per metric, the better of the two sides is green, the worse yellow (even: both green).
"""
import asyncio
import io
import json
import pickle
import re
import subprocess
import sys
from bisect import bisect_right
from pathlib import Path

import polars as pl
from PIL import Image, ImageDraw, ImageFont

from alpasim_utils.logs import async_read_pb_log

W, H = 1920, 1080
HALF = (W - 4) // 2                     # 958, 4 px divider
HEAD, MAIN_H = 60, 539                  # header, main camera (958 x 539 = 16:9)
BOT_Y = HEAD + MAIN_H                   # 599
BORDER = 4                              # frame around each half, in the side's accent colour
ACCENT_A, ACCENT_B = (201, 168, 92), (122, 128, 140)    # muted gold (left run), slate (right run)
BOT_H = H - BOT_Y                       # 481
SMALL = ["camera_cross_left_120fov", "camera_cross_right_120fov", "camera_rear_left_70fov",
         "camera_rear_right_70fov", "camera_front_tele_30fov"]
SHORT = {"camera_cross_left_120fov": "cross left", "camera_cross_right_120fov": "cross right",
         "camera_rear_left_70fov": "rear left", "camera_rear_right_70fov": "rear right",
         "camera_front_tele_30fov": "front tele"}
# AlpaSim default video (900 x 1000): BEV map and the front-wide overlay panel
BEV_BOX = (62, 28, 537, 503)
CAM_BOX = (30, 517, 872, 991)


def font(size, bold=True):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default(size)


F_HEAD, F_SUB, F_NAV, F_SMALL, F_STAT, F_COT = font(30), font(17, False), font(30), font(13), font(15), font(17)
COT_STRIP, COT_Y = 112, 80       # AlpaSim overlay strip height in the scaled panel; top of our reasoning box
GREEN, YELLOW, RED, GREY, LABEL = (70, 235, 110), (255, 205, 0), (255, 90, 90), (140, 140, 150), (190, 235, 200)
# per metric: which way is better, and the gap under which both sides count as even (both green)
BETTER = {"off": ("low", 0.05), "obst": ("high", 0.1)}


async def read_rollout(asl):
    cams, plans, start, now = {}, [], None, None
    async for m in async_read_pb_log(str(asl)):
        t = m.WhichOneof("log_entry")
        if t == "rollout_metadata":
            start = m.rollout_metadata.session_metadata.start_timestamp_us
        elif t == "driver_camera_image":
            ci = m.driver_camera_image.camera_image
            cams.setdefault(ci.logical_id, {})[ci.frame_end_us] = ci.image_bytes
        elif t == "driver_request":
            now = m.driver_request.time_now_us
        elif t == "driver_return":
            try:
                d = pickle.loads(m.driver_return.debug_info.unstructured_debug_info)
            except Exception:
                d = {}
            text = d.get("reasoning_text") or ""
            nav = re.match(r"\[([^\]]+)\]", text)
            plans.append((now, nav.group(1) if nav else d.get("command_name", "?"), text[nav.end():].strip() if nav else text))
    return start, cams, plans


def plan_times(driver_log):
    """Compute time of each plan in order, from the driver log (FPGA board time or GPU time)."""
    if not driver_log.exists():
        return []
    out = []
    for line in driver_log.read_text(errors="ignore").splitlines():
        m = re.search(r"\[device\] inference ([0-9.]+) s on the board", line) or re.search(r"plan in ([0-9.]+) s", line)
        if m:
            out.append(float(m.group(1)))
    return out


def metrics(run):
    df = pl.read_parquet(run / "aggregate" / "metrics_unprocessed.parquet")
    keys = ["collision_any", "dist_to_gt_trajectory", "dist_traveled_m", "min_distance_to_obstacle_m"]
    out = {}
    for k in keys:
        s = df.filter(pl.col("name") == k).sort("timestamps_us")
        out[k] = (s["timestamps_us"].to_list(), s["values"].to_list())
    return out


def at(series, ts):
    t, v = series
    i = bisect_right(t, ts) - 1
    return v[max(i, 0)] if v else float("nan")


def default_video_frames(run):
    mp4 = next((run / "aggregate" / "videos" / "all").glob("*.mp4"))
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    while True:
        b = p.stdout.read(900 * 1000 * 3)
        if len(b) < 900 * 1000 * 3:
            break
        yield Image.frombytes("RGB", (900, 1000), b)


def jpeg(b, size):
    im = Image.open(io.BytesIO(b))
    im.draft("RGB", (size[0] * 2, size[1] * 2))
    return im.convert("RGB").resize(size, Image.LANCZOS)


class Side:
    def __init__(self, run, name, sub, accent):
        self.run, self.name, self.sub, self.accent = Path(run).expanduser(), name, sub, accent
        asl = next(self.run.glob("rollouts/*/*/rollout.asl"))
        self.start, self.cams, self.plans = asyncio.run(read_rollout(asl))
        self.cam_ts = {c: sorted(v) for c, v in self.cams.items()}
        self.plan_now = [p[0] for p in self.plans]
        self.ptimes = plan_times(self.run.parent / f"{self.run.name}.driver.log")
        self.m = metrics(self.run)
        snr = self.run.parent / f"{self.run.name}.gt_snr.json"      # gt_snr.py: board vs GPU, same inputs
        self.snr = [r["snr_db"] for r in json.loads(snr.read_text())] if snr.exists() else None
        self.frames = default_video_frames(self.run)
        next(self.frames)                       # AlpaSim's frame 0 is the scene start; frame k >= 1 = camera frame k - 1
        print(f"{name}: {len(self.plans)} plans, {len(self.ptimes)} plan times, cameras {sorted(self.cams)}")

    def nearest(self, cam, ts):
        tl = self.cam_ts[cam]
        i = min(range(max(0, bisect_right(tl, ts) - 2), min(len(tl), bisect_right(tl, ts) + 1)), key=lambda j: abs(tl[j] - ts))
        return self.cams[cam][tl[i]]

    def stats(self, ts):
        i = bisect_right(self.plan_now, ts) - 1
        coll = at(self.m["collision_any"], ts)
        return {"coll": bool(coll and coll > 0), "off": at(self.m["dist_to_gt_trajectory"], ts),
                "obst": at(self.m["min_distance_to_obstacle_m"], ts),
                "snr": self.snr[i] if self.snr is not None and 0 <= i < len(self.snr) else None}

    def render(self, ts, st, colors):
        out = Image.new("RGB", (HALF, H), (18, 18, 22))
        d = ImageDraw.Draw(out)
        alp = next(self.frames, None)

        # header
        d.rectangle([0, 0, HALF, HEAD], fill=(22, 22, 27))
        d.rectangle([0, HEAD - 2, HALF, HEAD - 1], fill=self.accent)
        d.rectangle([16, 16, 20, HEAD - 16], fill=self.accent)
        d.text((30, 12), self.name, font=F_HEAD, fill=(255, 255, 255))
        x = 30 + d.textlength(self.name, font=F_HEAD) + 12
        d.text((x, 24), self.sub, font=F_SUB, fill=(170, 170, 180))
        t_rel = (ts - self.start) / 1e6
        i = bisect_right(self.plan_now, ts) - 1
        if i >= 0 and i < len(self.ptimes):
            ct = self.ptimes[i]
            comp = f"plan {i + 1}: {ct:.1f} s" if ct >= 1 else f"plan {i + 1}: {ct * 1000:.0f} ms"
        else:
            comp = "logged drive (first 2 s)"
        right = f"t = {t_rel:4.1f} s"
        d.text((HALF - 16 - d.textlength(right, font=F_SUB), 22), right, font=F_SUB, fill=(220, 220, 230))

        # main view: AlpaSim's front-wide panel with the plan overlay
        if alp is not None:
            out.paste(alp.crop(CAM_BOX).resize((HALF, MAIN_H), Image.LANCZOS), (0, HEAD))
            # AlpaSim burns its badge and reasoning box into the top of the panel; the panel is the raw camera
            # scaled 1:1, so patch that strip from the raw frame and draw the reasoning lower down (below)
            raw = jpeg(self.nearest("camera_front_wide_120fov", ts), (HALF, MAIN_H))
            out.paste(raw.crop((0, 0, HALF, COT_STRIP)), (0, HEAD))
        else:
            out.paste(jpeg(self.nearest("camera_front_wide_120fov", ts), (HALF, MAIN_H)), (0, HEAD))
        # nav banner (covers AlpaSim's own "Command:" badge)
        nav = self.plans[i][1] if i >= 0 else "logged drive"
        arrow = "→ " if "right" in nav.lower() else "← " if "left" in nav.lower() else "↑ "
        label = f"NAV  {arrow}{nav}"
        tw = d.textlength(label, font=F_NAV)
        d.rectangle([0, HEAD, 240, HEAD + 12], fill=(0, 0, 0))
        d.rounded_rectangle([10, HEAD + 4, 10 + tw + 28, HEAD + 10 + 50], radius=10, fill=(0, 0, 0))
        col = (255, 200, 0) if "turn" in nav.lower() else (120, 220, 255)
        d.text((24, HEAD + 18), label, font=F_NAV, fill=col)
        # the model's reasoning for that plan, under the nav banner
        cot = self.plans[i][2] if i >= 0 else ""
        if cot:
            lines, cur = [], "CoT:"
            for w in cot.split():
                if d.textlength(cur + " " + w, font=F_COT) > HALF - 64:
                    lines.append(cur)
                    cur = w
                else:
                    cur += " " + w
            lines = (lines + [cur])[:3]
            y0c = HEAD + COT_Y
            d.rounded_rectangle([10, y0c, HALF - 10, y0c + 16 + 24 * len(lines)], radius=8, fill=(20, 24, 60),
                                outline=(90, 100, 170))
            for j, ln in enumerate(lines):
                d.text((24, y0c + 8 + 24 * j), ln, font=F_COT, fill=(235, 235, 245))

        # bottom left: bird's-eye map
        # (portrait crop centred on the ego, so the camera tiles can be as tall as the row allows)
        rows = 3
        th_ = (BOT_H - (rows - 1) * 4) // rows                  # 157
        tw_ = th_ * 16 // 9                                     # 279
        bev_w = HALF - 2 * tw_ - 8                              # 392
        if alp is not None:
            x0b, y0b, x1b, y1b = BEV_BOX
            cw = round((x1b - x0b) * bev_w / BOT_H)
            cx = (x0b + x1b) // 2
            out.paste(alp.crop((cx - cw // 2, y0b, cx - cw // 2 + cw, y1b)).resize((bev_w, BOT_H), Image.LANCZOS), (0, BOT_Y))
        # bottom right: five cameras (2 x 3, last slot = live metrics)
        gx = bev_w + 4
        gy0 = BOT_Y + (BOT_H - rows * th_ - (rows - 1) * 4) // 2
        slots = SMALL + ["stats"]
        for k, cam in enumerate(slots):
            r, c = divmod(k, 2)
            x0, y0 = gx + c * (tw_ + 4), gy0 + r * (th_ + 4)
            if cam == "stats":
                d.rectangle([x0, y0, x0 + tw_, y0 + th_], fill=(28, 28, 34))
                if self.snr is not None:
                    snr = ("GT SNR", "logged drive" if st["snr"] is None else f"{st['snr']:.1f} dB",
                           GREY if st["snr"] is None else GREEN if st["snr"] >= 20 else YELLOW)
                else:
                    snr = None              # no board run here: leave the row empty so the metrics line up
                lines = [snr,
                         ("collision", "YES" if st["coll"] else "none", RED if st["coll"] else colors["coll"]),
                         ("off logged path", f"{st['off']:.2f} m", colors["off"]),
                         ("nearest obstacle", f"{st['obst']:.1f} m", colors["obst"])]
                lh = th_ // (len(lines) + 1)
                for j, row in enumerate(lines):
                    if row is None:
                        continue
                    k_, v, colr = row
                    yy = y0 + lh // 2 + j * lh + 4
                    d.text((x0 + 10, yy), k_, font=F_STAT, fill=LABEL)
                    d.text((x0 + tw_ - 10 - d.textlength(v, font=F_STAT), yy), v, font=F_STAT, fill=colr)
                continue
            out.paste(jpeg(self.nearest(cam, ts), (tw_, th_)), (x0, y0))
            lab = SHORT[cam]
            d.rectangle([x0, y0, x0 + d.textlength(lab, font=F_SMALL) + 8, y0 + 18], fill=(0, 0, 0))
            d.text((x0 + 4, y0 + 2), lab, font=F_SMALL, fill=(255, 255, 255))
        d.rectangle([0, 0, HALF - 1, H - 1], outline=self.accent, width=BORDER)
        return out


def compare(sa, sb):
    """Per metric: the better side green, the worse yellow (even within the tolerance: both green)."""
    ca, cb = {}, {}
    ca["coll"] = cb["coll"] = GREEN                     # a collision shows red on its own side
    for k, (way, tol) in BETTER.items():
        va, vb = sa[k], sb[k]
        if va != va or vb != vb or abs(va - vb) <= tol:
            ca[k] = cb[k] = GREEN
        else:
            a_wins = va < vb if way == "low" else va > vb
            ca[k], cb[k] = (GREEN, YELLOW) if a_wins else (YELLOW, GREEN)
    return ca, cb


def main(r1, n1, s1, r2, n2, s2, out):
    a, b = Side(r1, n1, s1, ACCENT_A), Side(r2, n2, s2, ACCENT_B)
    times = sorted(set(a.cam_ts["camera_front_wide_120fov"]) & set(b.cam_ts["camera_front_wide_120fov"]))
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", "10", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for n, ts in enumerate(times):
        frame = Image.new("RGB", (W, H), (10, 10, 12))
        sa, sb = a.stats(ts), b.stats(ts)
        ca, cb = compare(sa, sb)
        frame.paste(a.render(ts, sa, ca), (0, 0))
        frame.paste(b.render(ts, sb, cb), (HALF + 4, 0))
        p.stdin.write(frame.tobytes())
        if n % 50 == 0:
            print(f"  frame {n}/{len(times)}", flush=True)
    p.stdin.close()
    p.wait()
    print(f"{len(times)} frames -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 8:
        sys.exit(__doc__)
    main(*sys.argv[1:])
