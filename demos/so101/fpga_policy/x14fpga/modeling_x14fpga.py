"""Inference-only lerobot policy whose forward pass is the x14_lid program on the FPGA."""
import glob
import importlib
import os
import logging
import sys
import threading

import numpy as np
import torch
from torch import Tensor, nn

from lerobot.policies.pretrained import PreTrainedPolicy

from .configuration_x14fpga import X14fpgaConfig

logger = logging.getLogger(__name__)


class X14fpgaPolicy(PreTrainedPolicy):
    config_class = X14fpgaConfig
    name = "x14fpga"

    def __init__(self, config: X14fpgaConfig, **kwargs):
        super().__init__(config)
        self.config = config
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)  # safetensors needs one tensor
        self._board = None
        self._lock = threading.Lock()

    # -- board -------------------------------------------------------------------------------
    def _policy(self):
        if self._board is None:
            root = self.config.engine_root
            if root not in sys.path:
                sys.path.insert(0, root)
            model_dir = os.environ.get("X14_MODEL") or getattr(self.config, "model_dir", "x14_lid")
            mdir = os.path.join(root, "models", model_dir)
            # each family ships models/<dir>/<family>_lid_test.py (open_policy/decide) + <family>_lid_bin/ (compiled)
            tests = sorted(glob.glob(os.path.join(mdir, "x*_lid_test.py")))
            if not tests:
                raise FileNotFoundError(f"{mdir}: no x*_lid_test.py (unknown model directory)")
            test_name = os.path.basename(tests[0])[:-3]            # e.g. x88_lid_test
            bin_name = test_name[:-len("_test")] + "_bin"           # e.g. x88_lid_bin
            if not os.path.isdir(os.path.join(mdir, bin_name)):
                raise FileNotFoundError(f"{mdir}/{bin_name} missing: compile that model first")
            t = importlib.import_module(f"models.{model_dir}.{test_name}")
            engines = self.config.engines
            engines = engines if engines == "max" else int(engines)
            logger.info("x14fpga: MODEL=%s  bringing up board %s with %s engine(s) from models/%s/%s/",
                        model_dir, self.config.dev, engines, model_dir, bin_name)
            self._board = t.open_policy(dev=self.config.dev, engines=engines)
            logger.info("x14fpga: board ready")
        return self._board

    # -- lerobot interface -------------------------------------------------------------------
    def get_optim_params(self) -> list:
        return []

    def reset(self) -> None:
        pass

    def forward(self, batch: dict[str, Tensor]):
        raise NotImplementedError("x14fpga is inference-only")

    @staticmethod
    def _rgb_u8(t: Tensor):
        # PolicyRunner gives (1, 3, H, W) float in [0, 1]; the board wants H x W x 3 uint8.
        return (t[0].permute(1, 2, 0).clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        top = self._rgb_u8(batch["observation.images.top"])
        wrist = self._rgb_u8(batch["observation.images.wrist"])
        state = batch["observation.state"][0].float().cpu().numpy()
        with self._lock:
            policy = self._policy()
            # x88 bins each joint 0..255 over its training range for the prompt and does not clip, so a joint
            # outside that range (the all-zero warmup, or a real excursion) would crash it: clip to the range.
            stats = getattr(getattr(policy, "io", None), "stats", None)
            if isinstance(stats, dict) and "state_min" in stats and "state_max" in stats:
                state = np.clip(state, np.asarray(stats["state_min"], np.float32), np.asarray(stats["state_max"], np.float32))
            actions = policy.decide(top, wrist, state)                 # (50, 6) in joint units
        return torch.as_tensor(actions, dtype=torch.float32)[None]      # (1, 50, 6)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        return self.predict_action_chunk(batch)[:, 0]
