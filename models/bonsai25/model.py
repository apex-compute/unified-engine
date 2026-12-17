"""Greedy, tensor-parallel inference for the 27B Bonsai 2.5 MLX checkpoint."""
import json

CARDS = 2
CONTEXT = 16384
HIDDEN = 5120
VOCAB = 248320


def partition(blocks, rank, rotation=0):
    """Even contiguous blocks, rotating the extra MLP blocks across layers."""
    half, extra = divmod(blocks, CARDS)
    middle = (half + (extra if rotation % CARDS == 0 else 0)) * 1024
    return slice(0, middle) if rank == 0 else slice(middle, blocks * 1024)


def read_config(directory, context):
    config = json.loads((directory / "config.json").read_text())
    if (config.get("schema_version") != 2 or config.get("model_type") != "prism_hadamard_qwen35"
            or config.get("gdn_activation_layout") != "grouped"
            or config.get("quantization") != {"bits": 2, "group_size": 128, "mode": "affine"}):
        raise ValueError("Expected PrismML's grouped, affine 2-bit Bonsai 2.5 MLX checkpoint")
    cfg = config["text_config"]
    required = dict(hidden_size=HIDDEN, vocab_size=VOCAB, intermediate_size=17408, num_hidden_layers=64,
                    num_attention_heads=24, num_key_value_heads=4, head_dim=256, attn_output_gate=True,
                    attention_bias=False, hidden_act="silu", tie_word_embeddings=False,
                    linear_num_key_heads=16, linear_num_value_heads=48, linear_conv_kernel_dim=4,
                    linear_key_head_dim=128, linear_value_head_dim=128, rms_norm_eps=1e-6,
                    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 16)
    if (any(cfg.get(k) != v for k, v in required.items()) or cfg["max_position_embeddings"] < context
            or cfg["rope_parameters"]["partial_rotary_factor"] != 0.25
            or cfg["rope_parameters"]["rope_type"] != "default"
            or any(m["block"] != 1024 for m in config["modules"])):
        raise ValueError("Unsupported Bonsai 2.5 decoder geometry; expected the 27B checkpoint")
    return cfg


class ParallelModel:
    context = CONTEXT

    def __init__(self, directory, devices):
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer
        from .cards import Cards

        if len(devices) != CARDS:
            raise ValueError("Bonsai 2.5 needs two cards")
        cfg = read_config(directory, self.context)
        self.chat = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        eos = json.loads((directory / "generation_config.json").read_text())["eos_token_id"]
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.cards = Cards(devices, directory, cfg)
        self.resident_bytes = self.cards.resident_bytes

    def tokens(self, ids, limit, stop):
        if not ids or limit < 1 or len(ids) + limit > self.context:
            raise ValueError("Prompt and generation exceed the FPGA context")
        for pos, value in enumerate(ids):
            if stop.is_set():
                return
            token = self.cards.step(value, pos, pos == len(ids) - 1)
        for step in range(limit):
            if stop.is_set():
                return
            if step:
                token = self.cards.step(token, len(ids) + step - 1, True)
            yield token
            if token in self.eos:
                return

    def close(self):
        self.cards.close()
