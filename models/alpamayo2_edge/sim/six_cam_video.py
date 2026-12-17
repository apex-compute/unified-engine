"""All six cameras of an AlpaSim rollout in one mp4 (AlpaSim's own video shows one camera).

    ~/alpasim/.venv/bin/python models/alpamayo2_edge/sim/six_cam_video.py <run dir or rollout.asl> [out.mp4]

Reads the camera images the driver was sent (rollout.asl, driver_camera_image entries) and tiles
them 3 x 2 per 100 ms frame:  cross left | front wide | cross right
                              rear left  | front tele | rear right
Also writes one mp4 per camera next to the combined one (<out>_<camera>.mp4) so any view can be
cropped / used on its own. Frame rate = the cameras' 10 Hz.
"""
import asyncio
import io
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from alpasim_utils.logs import async_read_pb_log

GRID = [["camera_cross_left_120fov", "camera_front_wide_120fov", "camera_cross_right_120fov"],
        ["camera_rear_left_70fov", "camera_front_tele_30fov", "camera_rear_right_70fov"]]
import os
TILE_W, TILE_H = (int(x) for x in os.environ.get("TILE", "640x360").split("x"))   # TILE=960x540 for a 2880x1080 grid
TITLE = os.environ.get("TITLE", "")                                                # e.g. TITLE="apex on FPGA"
SINGLES = os.environ.get("SINGLES", "1") == "1"


async def read_frames(asl):
    frames = defaultdict(dict)      # camera -> {frame_end_us: jpeg bytes}
    async for m in async_read_pb_log(str(asl)):
        if m.WhichOneof("log_entry") == "driver_camera_image":
            ci = m.driver_camera_image.camera_image
            frames[ci.logical_id][ci.frame_end_us] = ci.image_bytes
    return frames


def ffmpeg_writer(path, w, h, fps=10):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)],
                            stdin=subprocess.PIPE)


def main(src, out=None):
    src = Path(src).expanduser()
    asl = src if src.suffix == ".asl" else next(src.glob("rollouts/*/*/rollout.asl"))
    out = Path(out) if out else (src if src.is_dir() else src.parent) / "six_cams.mp4"
    frames = asyncio.run(read_frames(asl))
    print(f"{asl}\n cameras: " + ", ".join(f"{c} ({len(v)} frames)" for c, v in sorted(frames.items())))
    missing = [c for row in GRID for c in row if c not in frames]
    if missing:
        print(" missing:", missing)
    # one row of the video per time step of the front wide camera (all cameras are 10 Hz, same clock)
    times = sorted(frames.get("camera_front_wide_120fov") or next(iter(frames.values())))
    latest = {c: sorted(v) for c, v in frames.items()}

    def image(cam, t):
        ts = latest.get(cam)
        if not ts:
            return Image.new("RGB", (TILE_W, TILE_H))
        best = min(ts, key=lambda x: abs(x - t))
        return Image.open(io.BytesIO(frames[cam][best])).convert("RGB")

    t0 = times[0]
    grid = ffmpeg_writer(out, TILE_W * 3, TILE_H * 2)
    singles = {}
    for t in times:
        canvas = Image.new("RGB", (TILE_W * 3, TILE_H * 2))
        for r, row in enumerate(GRID):
            for c, cam in enumerate(row):
                im = image(cam, t)
                if SINGLES:
                    if cam not in singles:
                        singles[cam] = (ffmpeg_writer(out.with_name(f"{out.stem}_{cam}.mp4"), *im.size), im.size)
                    w = singles[cam]
                    w[0].stdin.write(im.resize(w[1]).tobytes())
                tile = im.resize((TILE_W, TILE_H))
                d = ImageDraw.Draw(tile)
                label = f"{cam.replace('camera_', '')}  t={(t - t0) / 1e6:5.1f}s"
                fs = max(11, TILE_H // 22)
                d.rectangle([0, 0, d.textlength(label, font_size=fs) + 10, fs + 8], fill=(0, 0, 0))
                d.text((5, 4), label, fill=(255, 255, 255), font_size=fs)
                canvas.paste(tile, (c * TILE_W, r * TILE_H))
        if TITLE:
            d = ImageDraw.Draw(canvas)
            tw = d.textlength(TITLE, font_size=28)
            d.rectangle([(canvas.width - tw) / 2 - 10, canvas.height - 48, (canvas.width + tw) / 2 + 10, canvas.height - 8], fill=(0, 0, 0))
            d.text(((canvas.width - tw) / 2, canvas.height - 44), TITLE, fill=(255, 220, 0), font_size=28)
        grid.stdin.write(canvas.tobytes())
    for p in [grid] + [w[0] for w in singles.values()]:
        p.stdin.close()
        p.wait()
    print(f" {len(times)} frames -> {out} (+ {len(singles)} single-camera mp4s next to it)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(*sys.argv[1:3])
