from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.optim.optimizers import AdamWConfig


@PreTrainedConfig.register_subclass("x14fpga")
@dataclass
class X14fpgaConfig(PreTrainedConfig):
    """x14_lid on the board: 2 cameras 480x640 + 6 joints -> 50 actions at 20 fps. Inference only."""

    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50
    engine_root: str = "/home/apex/Desktop/unified-engine"   # unified-engine checkout holding models/<model_dir>
    model_dir: str = "x14_lid"                                # models/<model_dir>/x14_lid_test.py + x14_lid_bin/; env X14_MODEL overrides
    dev: str = "xdma0"
    engines: str = "max"                                      # number of engines, or max

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_obs_steps != 1:
            raise ValueError("x14fpga uses the current observation only")
        if not 0 < self.n_action_steps <= self.chunk_size:
            raise ValueError("n_action_steps must be in (0, chunk_size]")

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig()

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        for key in ("observation.images.top", "observation.images.wrist", "observation.state"):
            if key not in (self.input_features or {}):
                raise ValueError(f"x14fpga needs input feature {key}")
