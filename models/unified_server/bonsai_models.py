"""Bonsai catalog and resident text chat for one or two INT2 cards."""
import argparse
import json
import os
import re
import time
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1]
PARALLEL = {"bonsai25": 2}
MODELS = {
    "bonsai": ("Ternary Bonsai 1.7B", "1.7b"),
    "bonsai8b": ("Ternary Bonsai 8B", "8b"),
    "bonsai25": ("Bonsai 2.5 27B (2 cards)", None),
}


def device_group(value):
    """Resolve PCI addresses before checking uniqueness (including mixed aliases)."""
    if not value:
        return ()
    devices = []
    for item in value.split(","):
        name = item.strip()
        if re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", name):
            nodes = list((Path("/sys/bus/pci/devices") / name.lower() / "xdma").glob("xdma*_user"))
            if len(nodes) != 1:
                raise argparse.ArgumentTypeError(f"No unique XDMA device bound to {name}")
            name = nodes[0].name.removesuffix("_user")
        if not re.fullmatch(r"xdma[0-9]+", name):
            raise argparse.ArgumentTypeError(f"Expected an XDMA name or PCI address, got {name!r}")
        devices.append(name)
    if len(devices) != 2 or len(set(devices)) != 2:
        raise argparse.ArgumentTypeError("Bonsai 2.5 needs two distinct INT2 cards")
    return tuple(devices)


def directory(model):
    if model in PARALLEL:
        return Path(os.environ.get("BONSAI25_MODEL_DIR", MODELS_DIR / "bonsai25")).expanduser()
    return MODELS_DIR / model


def static(model, devices=(), dev="xdma0"):
    path = directory(model)
    if model in PARALLEL:
        file = path / "model.safetensors"
        try:
            cfg = json.loads((path / "config.json").read_text())["text_config"]
        except (OSError, ValueError, KeyError, TypeError):
            cfg = {}
        from models.bonsai25.model import CONTEXT
        count = PARALLEL[model]
        devices = devices[:count]
        context = CONTEXT
        notes = [f"{count} INT2 cards split each decoder layer. Attention, cache, reductions and argmax "
                 "run on the FPGAs. The host relays the partial results."]
        if len(devices) < count:
            notes.append(f"Configure {count} cards with --bonsai-devices to enable this setup.")
    else:
        file = path / "bundle/params.bin"
        cfg = {}
        context = 4096
        devices = (devices or (dev,))[:1]
        notes = ["One INT2 card. The runner prepares the pinned checkpoint and decoder bundle on first use."]
    return {"devices": devices, "max_context": context, "layers": cfg.get("num_hidden_layers"), "hidden": cfg.get("hidden_size"),
            "engines": PARALLEL.get(model, 1), "notes": notes, "ready": file.is_file(),
            "weights_file": {"name": file.name, "bytes": file.stat().st_size if file.is_file() else 0},
            "programs": []}


class SingleCard:
    def __init__(self, model, device):
        from models.bonsai import bonsai_test, session, weights

        size = MODELS[model][1]
        path = directory(model)
        width = bonsai_test.detect_axi_width(session.core, device, None, model_size=size)
        session.core.configure_clock_from_hardware()
        args = argparse.Namespace(model_size=size, model_dir=path, axi_width=width, engines=1,
                                  output_mode="argmax", context_length=4096, recompile=False)
        self.bundle = session.load_bundle(bonsai_test.prepare_bundle(args, session, weights))
        self.chat = session.tokenizer_for(self.bundle.model_manifest, cache_dir=path / "tokenizer")
        self.tokenizer = self.chat.backend_tokenizer
        self.eos = {self.chat.eos_token_id}
        self.context = self.bundle.memory["context_length"]
        self.engine = session.HardwareEngine(dram_base=self.bundle.memory["dram_base"],
                                             dram_bytes=self.bundle.memory["dram_bytes"])
        self.bundle.check_hardware(self.engine)
        self.bundle.load(self.engine)
        self.resident_bytes = self.bundle.model_manifest["weights_bytes"]

    def tokens(self, ids, limit, stop):
        self.bundle.reset(self.engine)
        for i, token in enumerate(ids):
            if stop.is_set():
                return
            output = self.bundle.step(self.engine, token, include_logits=i == len(ids) - 1)
        for i in range(limit):
            if i:
                output = self.bundle.step(self.engine, output)
            yield output
            if output in self.eos or stop.is_set():
                return

    def close(self):
        self.engine.close()


class Chat:
    def __init__(self, model, devices, stop, status):
        start = time.monotonic()
        self.stop, self.status = stop, status
        if model not in PARALLEL:
            devices = devices[:1]
        self.devices = list(devices)
        if model in PARALLEL:
            if len(devices) != PARALLEL[model]:
                raise ValueError(f"{model} needs {PARALLEL[model]} INT2 cards")
            from models.bonsai25.model import ParallelModel
            path = directory(model)
            if not (path / "model.safetensors").is_file():
                raise FileNotFoundError(f"Set BONSAI25_MODEL_DIR to the local MLX checkpoint (looked in {path})")
            self.backend = ParallelModel(path, devices)
        else:
            self.backend = SingleCard(model, devices[0])
        self.load_s = time.monotonic() - start

    def close(self):
        self.backend.close()

    def info(self):
        return {"devices": self.devices, "engines": len(self.devices), "hw_info": "INT2 on " + ", ".join(self.devices),
                "load_s": self.load_s, "weights_dram_bytes": self.backend.resident_bytes}

    def generate(self, request, on_token):
        from tokenizers.decoders import DecodeStream

        backend = self.backend
        started = time.monotonic()
        rendered = backend.chat.apply_chat_template(request["messages"], tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
        ids = backend.tokenizer.encode(rendered, add_special_tokens=False).ids
        if not 0 < len(ids) < backend.context:
            raise ValueError(f"The rendered prompt needs {len(ids)} tokens in a {backend.context}-token context")
        limit = min(request["max_new_tokens"], backend.context - len(ids))
        self.status("prefill")
        stream = DecodeStream(skip_special_tokens=True)
        before = backend.cards.counters() if hasattr(backend, "cards") else {}
        generated = []
        first = None
        for token in backend.tokens(ids, limit, self.stop):
            if first is None:
                first = time.monotonic()
            generated.append(token)
            if on_token(token, stream.step(backend.tokenizer, token) or ""):
                break
        end = time.monotonic()
        text = backend.tokenizer.decode(generated, skip_special_tokens=True)
        if not text.strip() and not self.stop.is_set() and generated and generated[-1] in backend.eos:
            raise ValueError("The model ended its answer without producing visible text.")
        metrics = {"text": text, "prompt_tokens": len(ids), "generated_tokens": len(generated),
                   "wall_s": end - started, "ttft_wall_s": first - started if first else None,
                   "decode_wall_tok_s": (len(generated) - 1) / (end - first) if len(generated) > 1 and end > first else None}
        if before:
            after = backend.cards.counters()
            metrics["program_launches_per_card"] = {d: after[d] - count for d, count in before.items()}
        return metrics
