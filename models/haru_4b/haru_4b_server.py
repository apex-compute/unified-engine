#!/usr/bin/env python3
"""Haru-4B live web demo on the accelerator.

Serves the upstream Haru web demo (github.com/higurashi-ai/Haru: browser client, mic in,
speaker out, WebSocket / WebRTC transport, playout buffers) with the model running on the
FPGA instead of the GPU.  The upstream server takes a pluggable backend
(``haru.backends.Backend``: ``load()``, ``open(settings) -> Conversation`` with
``start()`` / ``step(user_frame)``); this file is that backend, a thin wrapper around
``haru_4b_test.DeviceSession``.  No model arithmetic happens here.

Needs the upstream package (pip install -e Haru/haru) and the 8-engine board.

    python models/haru_4b/haru_4b_server.py --dev xdma0            # then open http://localhost:8998

Limits to know before a demo (see README):
  * a conversation is at most ``max_context`` positions = prompt (character card tokens +
    one position per 133 ms of voice reference) + one per 133 ms of talking.  With the
    512-position cap that is about a minute, so the voice reference is trimmed to
    ``--reference-seconds`` and the conversation ends when the context is full;
  * starting a conversation replays the prompt on the device, ~72 ms per position;
  * the flow head's guidance scale is folded into the device weights (1.5): the client's
    guidance setting is ignored;
  * one conversation at a time.
"""
import argparse
import asyncio
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent))
sys.path.insert(0, str(_THIS.parents[2]))

import haru_4b_test as T                                   # noqa: E402  (the accelerator path)
import haru_4b_cpu_reference as ref                        # noqa: E402  (host plumbing only)

logger = logging.getLogger("haru_4b_server")
FRAME_SAMPLES = 3200


class FpgaConversation:
    """One live conversation on the device.  Calls run on the backend's worker thread."""

    def __init__(self, backend: "FpgaBackend", settings):
        self._b = backend
        self._settings = settings
        self._sess = None
        self._tail = torch.zeros(6)
        self._index = 0

    def _frame(self, out, started: float, done: bool = False):
        from haru.session import Frame
        audio, token, text = out
        frame = Frame(audio=np.asarray(audio, dtype=np.float32), token=int(token), text=text,
                      index=self._index, seconds=time.perf_counter() - started, done=done)
        self._index += 1
        return frame

    def _start(self):
        b, s = self._b, self._settings
        started = time.perf_counter()
        seed = s.seed if s.seed is not None else int.from_bytes(os.urandom(4), "little")
        args = SimpleNamespace(temperature=s.temperature, top_k=s.top_k, seed=seed,
                               text_rerank=b.text_rerank)
        self._sess = T.DeviceSession(b.st, b.embed, b.tokenizer, b.cfg, args)
        card = b.tokenizer.encode(f"<|im_start|>system\n{s.system_prompt}<|im_end|>\n",
                                  add_special_tokens=False).ids if s.system_prompt else []
        reference = None
        if s.reference is not None and len(s.reference):
            pcm = ref.prepare_reference(np.asarray(s.reference, dtype=np.float32), b.reference_seconds)
            # prompt positions = card + reference frames + 2; keep room to talk
            room = b.ue.max_context - len(card) - 2 - b.min_live_frames
            if room < 8:
                raise ValueError(
                    f"character card is {len(card)} tokens: with max_context {b.ue.max_context} "
                    f"it leaves no room for a voice reference and {b.min_live_frames} frames of talk")
            pcm = pcm[-room * FRAME_SAMPLES:]
            reference = torch.from_numpy(np.ascontiguousarray(pcm))
        elif len(card) + 2 + b.min_live_frames > b.ue.max_context:
            raise ValueError(f"character card is {len(card)} tokens: too long for max_context {b.ue.max_context}")
        out = self._sess.start(s.system_prompt, reference, s.speak_first)
        self._budget = min(s.max_frames, b.ue.max_context - self._sess.prompt_length)
        logger.info("conversation: prompt %d positions (card %d) in %.1f s; room for %d frames = %.0f s",
                    self._sess.prompt_length, len(card), time.perf_counter() - started,
                    self._budget, self._budget * FRAME_SAMPLES / ref.SAMPLE_RATE)
        b.frame_ms.clear()
        return self._frame(out, started)

    def _step(self, user_audio):
        started = time.perf_counter()
        frame = torch.from_numpy(np.ascontiguousarray(np.asarray(user_audio, dtype=np.float32)))
        out = self._sess.step(frame, self._tail)
        self._tail = frame[-6:]
        f = self._frame(out, started, done=self._index + 1 >= self._budget)
        ms = self._b.frame_ms
        ms.append(1000.0 * f.seconds)
        if len(ms) % 150 == 0:                                  # every 20 s of conversation
            w = np.array(ms[-150:])
            logger.info("frames %d-%d: %.1f ms median, %.1f max, %d over %.1f ms",
                        len(ms) - 150, len(ms), np.median(w), w.max(), int((w > 133.3).sum()), 133.3)
        return f

    async def start(self):
        return await self._b.run(self._start)

    async def step(self, user_audio):
        return await self._b.run(self._step, user_audio)

    async def close(self) -> None:
        self._sess = None


class FpgaBackend:
    """The whole model on the accelerator; one dedicated thread owns the device."""

    def __init__(self, dev: str, engines: int, lm_quant: str, max_context: int,
                 reference_seconds: float, min_live_seconds: float, text_rerank: int):
        self.dev, self.engines, self.lm_quant, self.max_context = dev, engines, lm_quant, max_context
        self.reference_seconds = reference_seconds
        self.min_live_frames = int(min_live_seconds * ref.SAMPLE_RATE / FRAME_SAMPLES)
        self.text_rerank = text_rerank
        self.frame_ms: list = []
        self._ready = False
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="haru-fpga")

    async def run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self._worker, fn, *args)

    async def load(self) -> None:
        await self.run(self._load)
        self._ready = True

    def ready(self) -> bool:
        return self._ready

    async def open(self, settings) -> FpgaConversation:
        if not self._ready:
            raise RuntimeError("the device is not loaded")
        return FpgaConversation(self, settings)

    def _load(self) -> None:
        """The same bring-up as haru_4b_test.main(): weights, LM program, stage programs."""
        started = time.perf_counter()
        with open(T.CONFIG_PATH) as f:
            self.cfg = cfg = json.load(f)
        T.LM_QUANT = self.lm_quant
        T.set_dma_device(self.dev)
        T.DMA_DEVICE_H2C = T.user_dma_core.DMA_DEVICE_H2C
        T.DMA_DEVICE_C2H = T.user_dma_core.DMA_DEVICE_C2H
        T.user_dma_core.configure_clock_from_hardware()
        files = ref.ensure_weights()
        checkpoint = files["model.safetensors"]
        weights = T.load_or_build_weights(checkpoint, cfg)
        stage_w = T.load_or_build_stage_weights(checkpoint, cfg)
        with T._quiet():
            self.ue = ue = T.Haru4bUnifiedEngine(device="cpu", multi_core=self.engines)
            from multi_engine_decode import reset_engine_queues
            reset_engine_queues(self.engines)
            ue._preallocate_identity_matrix()
            ue.prepare_inference(weights, max_context=self.max_context)
            del weights
            ue.compile_decoder()
        self.st = T.HaruStages(ue, stage_w, cfg)
        del stage_w
        if "frame" not in self.st.prog:
            raise RuntimeError("the whole-frame device program was not built")
        self.embed = T._load_embedding(checkpoint)
        self.tokenizer = ref.load_tokenizer(files["tokenizer.json"])
        logger.info("device ready in %.0f s: %d engines, %s weights, max_context %d",
                    time.perf_counter() - started, self.engines, self.lm_quant, ue.max_context)


def main(argv=None) -> None:
    from aiohttp import web
    from haru import server as up

    parser = up.build_parser()
    fpga = parser.add_argument_group("accelerator backend")
    fpga.add_argument("--dev", default="xdma0", help="XDMA device of the board")
    fpga.add_argument("--engines", type=int, default=8)
    fpga.add_argument("--lm-quant", choices=["int8", "fp4", "fit4"], default="int8",
                      help="int8 is the quality profile (see README); fp4 is faster and degenerate; "
                           "fit4 = 4-bit weights fitted to the original model off-device (experimental)")
    fpga.add_argument("--max-context", type=int, default=512)
    fpga.add_argument("--short-card", action=argparse.BooleanOptionalAction, default=True,
                      help="open the page with a minimal character card (few prompt positions: "
                           "faster start, more room to talk) instead of the upstream example card")
    fpga.add_argument("--reference-seconds", type=float, default=6.0,
                      help="voice reference kept (each second is 7.5 prompt positions)")
    fpga.add_argument("--min-live-seconds", type=float, default=30.0,
                      help="talk time the prompt must leave free; the reference is trimmed to fit")
    fpga.add_argument("--text-rerank", type=int, default=96)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("aioice").setLevel(logging.WARNING)
    if args.lm_quant == "int8" and args.engines != 8:
        parser.error("--lm-quant int8 needs --engines 8")

    backend = FpgaBackend(args.dev, args.engines, args.lm_quant, args.max_context,
                          args.reference_seconds, args.min_live_seconds, args.text_rerank)
    options = up.ServerOptions(
        static_dir=args.static, max_sessions=1, time_limit_seconds=args.time_limit,
        default_language=args.language, temperature=args.temperature, top_k=args.top_k,
        seed=args.seed, network_profile=args.network_profile,
        buffers={flag: getattr(args, flag) for flag in up.BUFFER_FLAGS if getattr(args, flag) is not None},
        webrtc=args.webrtc, ice_servers_file=args.ice_servers)
    demo = up.DemoServer(backend, options)
    if args.short_card:
        # the page's default card: every token is a prompt position replayed at start-up and
        # taken out of the 512-position conversation
        for code in list(demo.assets.presets):
            demo.assets.presets[code] = [{"id": "chat", "card": {
                "persona": "Haru is a senior in college. Haru stops talking and doesn't ramble. "
                           "Haru only answers when asked a question promptly.",
                "name": "Haru", "backchannel": "mid",
                "relationship": "Haru and the other person have never met before.",
                "situation": "The two are meeting for the first time and just chatting. Turn taking is important"}}]
    app = demo.build_app()
    logger.info("serving on http://%s:%d (the device is loading, ~1-2 min)", args.host, args.port)
    web.run_app(app, host=args.host, port=args.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
