#!/usr/bin/env python3
"""AlpaSim driver plugin for comma.ai Springbok (entry point group `alpasim.models`).

comma's openpilot 1.0 model card reports Springbok in AlpaSim's public 26.01 evaluation
(AlpaSim @ 58d2559) but not how it was connected. This file follows openpilot's own model
daemon (openpilot master, selfdrive/modeld/modeld.py, read 2026-12-18) so the model sees what
it sees in a car, and changes nothing inside AlpaSim:

  cameras   The two model inputs are 512 x 256 views in openpilot's calibrated frame (level,
            straight ahead): narrow f = 910, wide f = 455. AlpaSim can override a camera's
            intrinsics and pose (runtime.extra_cameras), so the renderer draws those two views
            directly and nothing is warped here. RGB -> YUV420 is BT.601 limited range (the
            convention of openpilot's common/yuv.cc), packed as 6 half-size planes.
  rate      The model steps at 20 Hz: the cameras render every 50 ms, plans are asked for every
            100 ms, so each plan request runs the model on every frame it has not seen yet.
  state     The model keeps its own queues. They are reset when a new session starts.
  inputs    desire = 0 (openpilot without navigation), right-hand traffic, action_t =
            (lateral, longitudinal) lookahead seconds as modeld builds them.
  output    openpilot drives from the `action` head: curvature = lat accel / max(2.5, v)^2 and
            the longitudinal acceleration, smoothed over 0.3 s. AlpaSim's controller follows a
            trajectory, so the action is rolled out as a constant-curvature, constant-
            acceleration path from the rear axle (SPRINGBOK_DRIVE=action, the default).
            SPRINGBOK_DRIVE=plan returns the off-policy `plan` head's positions instead.

Environment:
  SPRINGBOK_BACKEND   host (published weights, PyTorch) | device (the accelerator, from bins)
  SPRINGBOK_DRIVE     action | plan
  SPRINGBOK_DESIRE    none | route   (route: a turn pulse when AlpaSim's command becomes LEFT / RIGHT)
  SPRINGBOK_ACTION_T  "lat,long" seconds, default 0.275,0.525
  SPRINGBOK_DEV, SPRINGBOK_ENGINES, SPRINGBOK_COOLDOWN   device backend: xdma0, max, idle seconds per step
  SPRINGBOK_DUMP_DIR  write inputs / outputs per plan (npz) and a few input frames (png)

The host-side maths runs without AlpaSim:  python models/springbok/sim/alpasim_springbok_driver.py --selfcheck
"""

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(MODEL_DIR))

try:
    from alpasim_driver.models.base import BaseTrajectoryModel, DriveCommand, ModelPrediction

    HAVE_ALPASIM = True
except ImportError:  # offline stand-ins, enough for --selfcheck
    HAVE_ALPASIM = False

    class DriveCommand:
        LEFT, STRAIGHT, RIGHT, UNKNOWN = 0, 1, 2, 3

    @dataclass
    class ModelPrediction:
        candidate_positions: np.ndarray
        candidate_rotations: np.ndarray

        @classmethod
        def from_planar(cls, trajectory_xy, headings):
            positions = np.zeros((len(trajectory_xy), 3))
            positions[:, :2] = trajectory_xy
            return cls(positions[None], np.zeros((1, len(headings), 3, 3)))

    class BaseTrajectoryModel:
        pass

NARROW_CAMERA = "camera_front_tele_30fov"    # rendered as openpilot's narrow model frame
WIDE_CAMERA = "camera_front_wide_120fov"     # rendered as openpilot's wide model frame
FRAME_H, FRAME_W = 256, 512
MODEL_DT_US = 50_000                         # 20 Hz
CONTEXT_LENGTH = 4                           # frames handed over per plan request (0.2 s; 2 are new)
OUTPUT_FREQUENCY_HZ = 10
HORIZON_S = 5.0

# openpilot constants (selfdrive/modeld/constants.py, modeld.py, controls/lib/drive_helpers.py)
T_IDXS = 10.0 * (np.arange(33) / 32.0) ** 2
PLAN_WIDTH = 15                              # position 0:3, velocity 3:6, accel 6:9, euler 9:12, rate 12:15
LONG_SMOOTH_SECONDS = 0.3
MAX_LATERAL_ACCEL = 3.0
MAX_CURVATURE = 0.2
DESIRE_TURN_LEFT, DESIRE_TURN_RIGHT = 1, 2   # cereal log.Desire
DEFAULT_ACTION_T = (0.275, 0.525)            # lat: 0.2 delay + 0.075; long: 0.15 delay + 0.3 smoothing + 0.075
# The model's frame is forward-right-down, AlpaSim's rig is forward-left-up.
Y_SIGN = -1.0


def say(text):
    """Log line. Not print(): the accelerator code replaces builtins.print with a quiet version."""
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


# ----------------------------------------------------------------------------- frames

def rgb_to_planes(rgb):
    """HWC uint8 RGB (256 x 512) -> uint8 [6, 128, 256]: the four Y phases, then U, V."""
    assert rgb.shape == (FRAME_H, FRAME_W, 3) and rgb.dtype == np.uint8, (rgb.shape, rgb.dtype)
    r, g, b = (rgb[:, :, k].astype(np.int32) for k in range(3))
    y = np.clip((((b * 13 + g * 65 + r * 33) + 64) >> 7) + 16, 0, 255)
    rs, gs, bs = ((c[0::2, 0::2] + c[0::2, 1::2] + c[1::2, 0::2] + c[1::2, 1::2] + 2) >> 2 for c in (r, g, b))
    # full BT.601 chroma (112 / 74 / 38 on the 2x2 mean, as libyuv). openpilot's Python sim port
    # applies the half-size coefficients to the mean, which halves the chroma; not copied.
    u = np.clip((bs * 112 - gs * 74 - rs * 38 + 0x8080) >> 8, 0, 255)
    v = np.clip((rs * 112 - gs * 94 - bs * 18 + 0x8080) >> 8, 0, 255)
    return np.stack([y[0::2, 0::2], y[1::2, 0::2], y[0::2, 1::2], y[1::2, 1::2], u, v]).astype(np.uint8)


_warned_size = False


def as_model_rgb(image):
    """Whatever the driver hands over -> HWC uint8 RGB at 256 x 512."""
    global _warned_size
    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
    image = np.ascontiguousarray(np.asarray(image)[:, :, :3], dtype=np.uint8)
    if image.shape[:2] != (FRAME_H, FRAME_W):
        import cv2

        if not _warned_size:
            say(f"[springbok] frames arrive as {image.shape[1]}x{image.shape[0]}, resizing to "
                  f"{FRAME_W}x{FRAME_H}: check runtime.extra_cameras")
            _warned_size = True
        image = cv2.resize(image, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    return image


# ----------------------------------------------------------------------------- outputs

def parse_outputs(outputs, slices):
    """Flat `outputs` vector -> the pieces used here (means only)."""
    outputs = np.asarray(outputs, dtype=np.float64).reshape(-1)
    a, b = slices["plan"]
    plan = outputs[a:a + 33 * PLAN_WIDTH].reshape(33, PLAN_WIDTH)
    a, b = slices["action"]
    action = outputs[a:a + 2]
    a, b = slices["pose"]
    return {"plan": plan, "action": action, "pose": outputs[a:a + 6]}


def smooth_value(value, previous, tau, dt=MODEL_DT_US / 1e6):
    alpha = 1.0 - np.exp(-dt / tau) if tau > 0 else 1.0
    return alpha * value + (1.0 - alpha) * previous


def curvature_from_action(lat_accel, v_ego):
    """openpilot's desired curvature (positive = right) with its acceleration and curvature limits."""
    v = max(2.5, v_ego)
    curvature = lat_accel / v ** 2
    limit = MAX_LATERAL_ACCEL / v ** 2
    return float(np.clip(np.clip(curvature, -limit, limit), -MAX_CURVATURE, MAX_CURVATURE))


def rollout_action(v_ego, accel, curvature, horizon_s=HORIZON_S, hz=OUTPUT_FREQUENCY_HZ):
    """Constant-curvature, constant-acceleration path of the rear axle in the rig frame.
    curvature is openpilot's (positive = right). Returns (xy [N, 2], headings [N])."""
    t = np.arange(1, int(round(horizon_s * hz)) + 1) / hz
    v_ego = max(float(v_ego), 0.0)
    if v_ego < 0.3 and accel < 0.1:                   # openpilot's should_stop
        return np.zeros((len(t), 2)), np.zeros(len(t))
    tt = np.minimum(t, v_ego / -accel) if accel < 0 else t          # stop, do not reverse
    s = v_ego * tt + 0.5 * accel * tt ** 2
    k = Y_SIGN * curvature
    psi = k * s
    if abs(k) > 1e-6:
        xy = np.stack([np.sin(psi) / k, (1.0 - np.cos(psi)) / k], -1)
    else:
        xy = np.stack([s, np.zeros_like(s)], -1)
    return xy, psi


def plan_to_rig(plan, camera_x, horizon_s=HORIZON_S, hz=OUTPUT_FREQUENCY_HZ):
    """The plan head's positions (camera, forward-right-down) -> rear-axle path in the rig frame."""
    t = np.arange(1, int(round(horizon_s * hz)) + 1) / hz
    x = np.interp(t, T_IDXS, plan[:, 0])
    y = Y_SIGN * np.interp(t, T_IDXS, plan[:, 1])
    psi = Y_SIGN * np.interp(t, T_IDXS, plan[:, 11])
    # the camera sits camera_x ahead of the rear axle and swings with the heading
    xy = np.stack([x - camera_x * np.cos(psi) + camera_x, y - camera_x * np.sin(psi)], -1)
    return xy, psi


# ----------------------------------------------------------------------------- backends

class HostBackend:
    """The published weights in PyTorch (springbok_cpu_reference.Springbok)."""

    def __init__(self, device):
        import torch
        import springbok_cpu_reference as ref

        self.torch, self.ref = torch, ref
        cached = MODEL_DIR / "springbok_bin" / "reference_weights.pt"
        if not cached.exists():
            raise FileNotFoundError(
                f"{cached} missing: python models/springbok/springbok_cpu_reference.py --onnx "
                f"models/springbok/springbok_bin/big_driving_supercombo.onnx --save-weights {cached}")
        device = torch.device(device)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = ref.Springbok(str(cached), device, dtype)
        self.slices = ref.OUTPUT_SLICES
        self.reset()
        say(f"[host] Springbok on {device} ({dtype}) ready")

    def reset(self):
        self.state = self.model.init_state()

    def step(self, new_img, desire, traffic, action_t):
        dev = self.model.device
        args = [self.torch.from_numpy(np.ascontiguousarray(v)).to(dev) for v in (new_img, desire, traffic, action_t)]
        outputs, self.state = self.model.step(*args, self.state)
        return outputs.cpu().numpy()[0]


class DeviceBackend:
    """The accelerator: weights and programs from springbok_bin/, one model step per call."""

    def __init__(self):
        import springbok_cpu_reference as ref
        import springbok_test as T

        self.slices = ref.OUTPUT_SLICES
        self.cooldown = float(os.environ.get("SPRINGBOK_COOLDOWN", "0.4"))
        t0 = time.time()
        self.driver = T.open_driver(os.environ.get("SPRINGBOK_DEV", "xdma0"), os.environ.get("SPRINGBOK_ENGINES", "max"))
        self.steps, self.board_s = 0, 0.0
        say(f"[device] engines ready in {time.time() - t0:.1f} s ({self.driver.ue.NE} engines)")

    def reset(self):
        self.driver.reset()

    def step(self, new_img, desire, traffic, action_t):
        outputs = self.driver.step(new_img, desire, traffic, action_t)[0]
        if not np.isfinite(outputs).all():
            raise RuntimeError("[device] the board returned non-finite outputs")
        self.steps += 1
        self.board_s += self.driver.last_device_seconds
        if self.steps % 20 == 1:
            say(f"[device] step {self.steps}: {self.driver.last_device_seconds * 1e3:.1f} ms "
                  f"(mean {self.board_s / self.steps * 1e3:.1f} ms)")
        if self.cooldown > 0:
            time.sleep(self.cooldown)
        return outputs


def make_backend(device="cuda"):
    name = os.environ.get("SPRINGBOK_BACKEND", "host")
    if name == "host":
        return HostBackend(device)
    if name == "device":
        return DeviceBackend()
    raise ValueError(f"SPRINGBOK_BACKEND={name!r}: host or device")


# ----------------------------------------------------------------------------- the stateful policy

class SpringbokPolicy:
    """Frames in, trajectory out; owns the 20 Hz stepping and openpilot's action handling."""

    def __init__(self, backend):
        self.backend = backend
        self.drive = os.environ.get("SPRINGBOK_DRIVE", "action")
        assert self.drive in ("action", "plan"), self.drive
        self.desire_mode = os.environ.get("SPRINGBOK_DESIRE", "none")
        assert self.desire_mode in ("none", "route"), self.desire_mode
        self.action_t = np.array([[float(v) for v in os.environ.get(
            "SPRINGBOK_ACTION_T", ",".join(map(str, DEFAULT_ACTION_T))).split(",")]], dtype=np.float32)
        assert self.action_t.shape == (1, 2), self.action_t
        self.camera_x = float(os.environ.get("SPRINGBOK_CAM_X", "1.66"))
        self.traffic = np.array([[1.0, 0.0]], dtype=np.float32)      # index int(is_rhd): left-hand drive
        self.dump_dir = os.environ.get("SPRINGBOK_DUMP_DIR")
        if self.dump_dir:
            os.makedirs(self.dump_dir, exist_ok=True)
        self.sessions = 0
        self._session_key = None
        self._new_session()
        say(f"[springbok] drive={self.drive} desire={self.desire_mode} action_t={self.action_t[0].tolist()}")

    def _new_session(self):
        self.backend.reset()
        self.last_ts = None
        self.accel = 0.0
        self.prev_command = None
        self.steps = 0
        self.plans = 0
        self.log = []

    def _desire(self, command):
        """One-step pulse on the rising edge of a turn command (the model ends the manoeuvre itself)."""
        desire = np.zeros(8, dtype=np.float32)
        if self.desire_mode == "route" and command != self.prev_command:
            if command == DriveCommand.LEFT:
                desire[DESIRE_TURN_LEFT] = 1.0
            elif command == DriveCommand.RIGHT:
                desire[DESIRE_TURN_RIGHT] = 1.0
        self.prev_command = command
        return desire

    def predict(self, frames, speed, command, session_key=None):
        """frames: {camera id: [(timestamp_us, HWC RGB), ...]} oldest first. Returns (xy [N, 2], headings [N], info)."""
        narrow, wide = frames[NARROW_CAMERA], frames[WIDE_CAMERA]
        stamps = [int(ts) for ts, _ in narrow]
        if (session_key != self._session_key or self.last_ts is None or stamps[-1] < self.last_ts
                or stamps[-1] - self.last_ts > 1_000_000):
            if self.last_ts is not None:
                self.flush()
                self.sessions += 1
            self._new_session()
            self._session_key = session_key
        new = [i for i, ts in enumerate(stamps) if self.last_ts is None or ts > self.last_ts]
        if new and self.steps and stamps[new[0]] - self.last_ts != MODEL_DT_US and self.plans < 5:
            say(f"[springbok] frame spacing {stamps[new[0]] - self.last_ts} us, the model expects {MODEL_DT_US}")
        outputs, t0 = None, time.time()
        for i in new:
            pair = np.stack([rgb_to_planes(as_model_rgb(narrow[i][1])), rgb_to_planes(as_model_rgb(wide[i - len(narrow)][1]))])
            outputs = self.backend.step(pair, self._desire(command), self.traffic, self.action_t)
            self.last_out = out = parse_outputs(outputs, self.backend.slices)
            self.accel = smooth_value(out["action"][1], self.accel if self.steps else out["action"][1], LONG_SMOOTH_SECONDS)
            self.last_ts = stamps[i]
            self.steps += 1
        out = self.last_out
        curvature = curvature_from_action(out["action"][0], speed)
        if self.drive == "action":
            xy, headings = rollout_action(speed, self.accel, curvature)
        else:
            xy, headings = plan_to_rig(out["plan"], self.camera_x)
        info = {"ts": self.last_ts, "new_frames": len(new), "speed": float(speed), "accel": float(self.accel),
                "curvature": curvature, "action": out["action"].copy(), "plan": out["plan"].copy(),
                "pose": out["pose"].copy(), "xy": xy.copy(), "seconds": time.time() - t0}
        self.plans += 1
        if self.dump_dir:
            self.log.append(info)
            if self.plans == 1 or self.plans % 50 == 0:
                self._dump_frames(narrow[-1][1], wide[-1][1])
            if self.plans % 20 == 0:
                self.flush()
        if self.plans <= 3 or self.plans % 20 == 0:
            say(f"[springbok] plan {self.plans}: {len(new)} new frame(s), v {speed:.2f} m/s, model v {out['plan'][0, 3]:.2f}, "
                  f"lat {out['action'][0]:+.3f} long {out['action'][1]:+.3f} m/s2, {info['seconds'] * 1e3:.0f} ms")
        return xy, headings, info

    def _dump_frames(self, narrow, wide):
        from PIL import Image

        for name, image in (("narrow", narrow), ("wide", wide)):
            Image.fromarray(as_model_rgb(image)).save(os.path.join(self.dump_dir, f"s{self.sessions}_plan{self.plans:04d}_{name}.png"))

    def flush(self):
        if not (self.dump_dir and self.log):
            return
        keys = [k for k in self.log[0] if k != "seconds"] + ["seconds"]
        np.savez(os.path.join(self.dump_dir, f"session{self.sessions}.npz"),
                 **{k: np.array([entry[k] for entry in self.log]) for k in keys})


# ----------------------------------------------------------------------------- AlpaSim model

class SpringbokModel(BaseTrajectoryModel):
    def __init__(self, policy, camera_ids):
        missing = {NARROW_CAMERA, WIDE_CAMERA} - set(camera_ids)
        if missing or len(camera_ids) != 2:
            raise ValueError(f"Springbok needs exactly {NARROW_CAMERA} and {WIDE_CAMERA}, got {camera_ids}")
        self._policy = policy
        self._camera_ids = list(camera_ids)

    @classmethod
    def from_config(cls, model_cfg, device, camera_ids, context_length, output_frequency_hz):
        if output_frequency_hz not in (None, OUTPUT_FREQUENCY_HZ):
            raise ValueError(f"Springbok plugin returns {OUTPUT_FREQUENCY_HZ} Hz waypoints, config asks {output_frequency_hz}")
        return cls(SpringbokPolicy(make_backend(device)), camera_ids)

    def _encode_command(self, command):
        return command

    @property
    def camera_ids(self):
        return self._camera_ids

    @property
    def context_length(self):
        return CONTEXT_LENGTH

    @property
    def output_frequency_hz(self):
        return OUTPUT_FREQUENCY_HZ

    def predict(self, prediction_input):
        self._validate_cameras(prediction_input.camera_images)
        # the pose list object lives as long as the session does
        xy, headings, _ = self._policy.predict(prediction_input.camera_images, prediction_input.speed,
                                               prediction_input.command, id(prediction_input.ego_pose_history))
        return ModelPrediction.from_planar(xy, headings)


# ----------------------------------------------------------------------------- selfcheck

def selfcheck():
    rng = np.random.default_rng(0)
    # 1. colour: a flat grey maps to Y = 16 + 219 * level, U = V = 128; planes land where they should
    grey = np.full((FRAME_H, FRAME_W, 3), 128, np.uint8)
    planes = rgb_to_planes(grey)
    assert planes.shape == (6, 128, 256) and abs(int(planes[0, 0, 0]) - 126) <= 1 and (planes[4:] == 128).all(), planes[:, 0, 0]
    rgb = rng.integers(0, 256, (FRAME_H, FRAME_W, 3), dtype=np.uint8)
    planes = rgb_to_planes(rgb)
    yf = 16 + (65.481 * rgb[..., 0] + 128.553 * rgb[..., 1] + 24.966 * rgb[..., 2]) / 255
    full = np.zeros((FRAME_H, FRAME_W))
    full[0::2, 0::2], full[1::2, 0::2], full[0::2, 1::2], full[1::2, 1::2] = planes[:4]
    assert np.abs(full - yf).max() < 3.5, np.abs(full - yf).max()      # 7-bit integer coefficients
    red = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    red[..., 0] = 255
    p = rgb_to_planes(red)
    assert p[5, 0, 0] > 200 and p[4, 0, 0] < 128, p[:, 0, 0]          # red: V high, U low

    # 2. rollout: straight, a right turn (openpilot curvature > 0) goes to negative rig y, braking stops
    xy, psi = rollout_action(10.0, 0.0, 0.0)
    assert np.allclose(xy[-1], [50.0, 0.0]) and len(xy) == 50
    xy, psi = rollout_action(10.0, 0.0, 0.02)
    assert xy[-1, 1] < -10 and psi[-1] < 0 and abs(np.hypot(xy[-1, 0], xy[-1, 1] + 50.0) - 50.0) < 1e-6
    xy, _ = rollout_action(5.0, -2.5, 0.0)
    assert np.allclose(xy[-1], [5.0, 0.0]) and np.all(np.diff(xy[:, 0]) >= -1e-9)
    assert not rollout_action(0.1, 0.0, 0.0)[0].any()
    assert abs(curvature_from_action(100.0, 10.0) - 0.03) < 1e-9 and abs(curvature_from_action(1.0, 0.0) - 0.16) < 1e-9

    # 3. plan: the camera path of a pure right-hand arc maps back to the rear axle's arc
    radius, cam_x, speed = 40.0, 1.66, 8.0
    yaw = speed * T_IDXS / radius                                   # heading change, positive right
    plan = np.zeros((33, PLAN_WIDTH))
    axle = np.stack([radius * np.sin(yaw), radius * (1 - np.cos(yaw))], -1)          # forward, right
    plan[:, 0] = axle[:, 0] + cam_x * np.cos(yaw) - cam_x
    plan[:, 1] = axle[:, 1] + cam_x * np.sin(yaw)
    plan[:, 11] = yaw
    xy, psi = plan_to_rig(plan, cam_x)
    want, _ = rollout_action(speed, 0.0, 1.0 / radius)
    assert np.abs(xy - want).max() < 0.05, np.abs(xy - want).max()

    # 4. stepping: every unseen frame is one model step; a new session resets the queues
    class FakeBackend:
        slices = {"plan": (0, 990), "action": (990, 994), "pose": (994, 1006)}

        def __init__(self):
            self.resets, self.calls = 0, []

        def reset(self):
            self.resets += 1

        def step(self, new_img, desire, traffic, action_t):
            assert new_img.shape == (2, 6, 128, 256) and new_img.dtype == np.uint8
            self.calls.append(desire.copy())
            out = np.zeros(1006)
            out[990:992] = [0.5, 1.0]
            return out

    os.environ["SPRINGBOK_DESIRE"] = "route"
    backend = FakeBackend()
    policy = SpringbokPolicy(backend)

    def frames(last_us, n=CONTEXT_LENGTH):
        stamps = [last_us - (n - 1 - i) * MODEL_DT_US for i in range(n)]
        return {cam: [(ts, rgb) for ts in stamps] for cam in (NARROW_CAMERA, WIDE_CAMERA)}

    _, _, info = policy.predict(frames(1_000_000), 5.0, DriveCommand.STRAIGHT, "a")
    assert info["new_frames"] == 4 and len(backend.calls) == 4
    _, _, info = policy.predict(frames(1_100_000), 5.0, DriveCommand.RIGHT, "a")
    assert info["new_frames"] == 2 and len(backend.calls) == 6
    assert backend.calls[4][DESIRE_TURN_RIGHT] == 1 and not backend.calls[5].any()      # pulse, once
    xy, _, info = policy.predict(frames(1_100_000), 5.0, DriveCommand.RIGHT, "a")
    assert info["new_frames"] == 0 and len(backend.calls) == 6 and xy[-1, 1] < 0          # 0.5 m/s2 right
    resets = backend.resets
    _, _, info = policy.predict(frames(400_000), 5.0, DriveCommand.STRAIGHT, "b")
    assert backend.resets == resets + 1 and info["new_frames"] == 4
    print("selfcheck ok")


if __name__ == "__main__":
    if "--selfcheck" in sys.argv:
        selfcheck()
    else:
        print(__doc__)
