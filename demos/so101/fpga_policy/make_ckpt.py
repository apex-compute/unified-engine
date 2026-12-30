"""Write the loadable checkpoint directory for the x14fpga policy (config, dummy weights, identity processors)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import x14fpga  # noqa: F401
from x14fpga.configuration_x14fpga import X14fpgaConfig
from x14fpga.modeling_x14fpga import X14fpgaPolicy
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.processor import DeviceProcessorStep, PolicyProcessorPipeline, RenameObservationsProcessorStep
from lerobot.processor.converters import (batch_to_transition, policy_action_to_transition,
                                          transition_to_batch, transition_to_policy_action)

out = Path(__file__).parent / "ckpt"
cfg = X14fpgaConfig(
    input_features={
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
        "observation.images.wrist": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
    },
    output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
    device="cpu",
)
policy = X14fpgaPolicy(cfg)
policy.save_pretrained(out)                      # config.json + model.safetensors
pre = PolicyProcessorPipeline(
    steps=[RenameObservationsProcessorStep(rename_map={}), DeviceProcessorStep(device="cpu")],
    name="policy_preprocessor", to_transition=batch_to_transition, to_output=transition_to_batch)
post = PolicyProcessorPipeline(
    steps=[], name="policy_postprocessor",
    to_transition=policy_action_to_transition, to_output=transition_to_policy_action)
pre.save_pretrained(out, config_filename="policy_preprocessor.json")
post.save_pretrained(out, config_filename="policy_postprocessor.json")
print("wrote", sorted(p.name for p in out.iterdir()))
