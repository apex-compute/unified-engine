"""Greedy text inference with the Bonsai 2.5 MLX checkpoint on three Apex cards."""
import json
import math

import torch
from safetensors import safe_open


def rotate(x, block, signs, inverse=False):
    """Normalized Walsh-Hadamard on each block; the embedding reverses the sign step."""
    if not inverse:
        x = x * signs
    y = x.float().reshape(-1, block)
    width = 1
    while width < block:
        a, b = y.reshape(-1, 2, width).unbind(1)
        y = torch.stack((a + b, a - b), dim=1)
        width *= 2
    y = y.reshape(x.shape) / math.sqrt(block)
    return y * signs if inverse else y


def decode_rows(words, scales, biases):
    shifts = torch.arange(0, 32, 2)
    codes = (words.long().unsqueeze(-1) >> shifts) & 3
    return (codes.reshape(len(words), -1, 128) * scales.float().unsqueeze(-1)
            + biases.float().unsqueeze(-1)).reshape(len(words), -1)


class Projection(torch.nn.Module):
    def __init__(self, mod, tensors, cards):
        super().__init__()
        self.path = mod["path"]
        self.block = mod["block"]
        self.cards = cards
        prefix = "language_model." + self.path + "."
        self.signs = tensors.get_tensor(prefix + "signs")
        if self.block <= 0 or self.block & (self.block - 1) or self.signs.numel() % self.block:
            raise ValueError(f"Invalid Hadamard block for {self.path}")
        if not ((self.signs == 1) | (self.signs == -1)).all():
            raise ValueError(f"Invalid signs for {self.path}")
        self.embedding = mod["embedding"]
        if self.embedding:
            self.table = tuple(tensors.get_tensor(prefix + s) for s in ("weight", "scales", "biases"))

    def forward(self, x):
        if self.embedding:
            rows = tuple(torch.index_select(t, 0, x.flatten()) for t in self.table)
            embedded = decode_rows(*rows).reshape(*x.shape, -1)
            return rotate(embedded, self.block, self.signs, inverse=True)
        return self.cards.project(self.path, rotate(x, self.block, self.signs))


def read_config(directory):
    config = json.loads((directory / "config.json").read_text())
    if (config.get("schema_version") != 2 or config.get("model_type") != "prism_hadamard_qwen35"
            or config.get("gdn_activation_layout") != "grouped"
            or config.get("quantization") != {"bits": 2, "group_size": 128, "mode": "affine"}):
        raise ValueError("Expected PrismML's grouped, affine 2-bit Bonsai 2.5 MLX checkpoint")
    return config


def load_model(directory, config, cards):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    cfg = Qwen3_5TextConfig(**config["text_config"])
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg)
    with safe_open(directory / "model.safetensors", framework="pt") as weights:
        for mod in config["modules"]:
            model.set_submodule(mod["path"], Projection(mod, weights, cards), strict=True)
        params = {}
        for name, param in model.named_parameters():
            value = weights.get_tensor("language_model." + name)
            if name.endswith(".conv1d.weight"):
                value = value.transpose(1, 2).contiguous()
            elif name.endswith(("layernorm.weight", ".q_norm.weight", ".k_norm.weight")) or name == "model.norm.weight":
                # MLX stores gamma; the Transformers Qwen RMSNorm adds one to its parameter.
                value = value - 1
            if value.shape != param.shape:
                raise ValueError(f"{name}: expected {param.shape}, found {value.shape}")
            params[name] = value
        model.load_state_dict(params, strict=True, assign=True)
    return model.eval()


class ThreeCardModel:
    def __init__(self, directory, devices):
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer
        from .cards import ThreeCards

        config = read_config(directory)
        self.context = config["text_config"]["max_position_embeddings"]
        self.chat = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        eos = json.loads((directory / "generation_config.json").read_text())["eos_token_id"]
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.cards = ThreeCards(devices, directory, config["modules"])
        try:
            self.model = load_model(directory, config, self.cards)
        except BaseException:
            self.close()
            raise
        self.resident_bytes = self.cards.resident_bytes

    @torch.inference_mode()
    def tokens(self, ids, limit, stop):
        # Bound transient host activations. Each card executes prefill projections
        # in tiles of up to 32 rows; only the last prefill block needs vocabulary logits.
        cache = None
        for start in range(0, len(ids), 128):
            if stop.is_set():
                return
            block = torch.tensor([ids[start:start + 128]])
            if start + 128 < len(ids):
                cache = self.model.model(input_ids=block, past_key_values=cache, use_cache=True).past_key_values
            else:
                result = self.model(input_ids=block, past_key_values=cache, use_cache=True, logits_to_keep=1)
        for step in range(limit):
            if step:
                result = self.model(input_ids=torch.tensor([[token]]), past_key_values=result.past_key_values,
                                    use_cache=True, logits_to_keep=1)
            scores = result.logits[0, -1]
            if not torch.isfinite(scores).all():
                raise ArithmeticError("Non-finite output logits")
            token = int(scores.argmax())
            yield token
            if token in self.eos or stop.is_set():
                return

    def close(self):
        self.cards.close()
