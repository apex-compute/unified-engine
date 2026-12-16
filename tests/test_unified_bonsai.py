import json
import tempfile
import unittest
from pathlib import Path
import argparse
import struct
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from models.bonsai25.cards import Card, pack_rows, row_slice
from models.bonsai25.model import ThreeCardModel, decode_rows, rotate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models/unified_server"))
import andromeda_hw_info
import bonsai_models
import hardware
import unified_server


class BonsaiPacking(unittest.TestCase):
    def test_three_unequal_shards_match_affine_checkpoint(self):
        rng = np.random.default_rng(73)
        codes = rng.integers(0, 3, (640, 256), dtype=np.uint32)
        words = np.bitwise_or.reduce(codes.reshape(640, -1, 16) << (2 * np.arange(16, dtype=np.uint32)), axis=-1)
        scale = torch.tensor(rng.uniform(0.01, 0.3, (640, 2)), dtype=torch.float16)
        key = "language_model.linear"
        tensors = {key + ".weight": torch.from_numpy(words), key + ".scales": scale, key + ".biases": -scale}
        expected = (torch.from_numpy(codes.astype(np.int32)) - 1) * scale.float().repeat_interleave(128, 1)
        torch.testing.assert_close(decode_rows(torch.from_numpy(words), scale, -scale), expected)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "weights.safetensors"
            save_file(tensors, file)
            shards = []
            with safe_open(file, framework="pt") as weights:
                for rank in range(3):
                    packed, hw_scale = pack_rows(weights, "linear", row_slice(640, rank, 3))
                    self.assertTrue((hw_scale > 0).all())
                    codes = torch.stack([(packed >> shift) & 3 for shift in (0,2,4,6)],dim=-1).flatten(1).int()
                    self.assertFalse((codes == 2).any())
                    signed = torch.where(codes == 3, -1, codes)
                    shards.append(signed * hw_scale.float().repeat_interleave(128, 1))
        torch.testing.assert_close(torch.cat(shards), expected.bfloat16().float(), rtol=0, atol=0)

    def test_forward_and_inverse_sign_order_against_explicit_hadamard(self):
        h = torch.tensor([[1., 1., 1., 1.], [1., -1., 1., -1.],
                          [1., 1., -1., -1.], [1., -1., -1., 1.]]) / 2
        signs = torch.tensor([1., -1., -1., 1., -1., -1., 1., -1.])
        x = torch.arange(16, dtype=torch.float32).reshape(2, 8)
        y = ((x * signs).reshape(-1, 4) @ h).reshape_as(x)
        torch.testing.assert_close(rotate(x, 4, signs), y)
        torch.testing.assert_close(rotate(y, 4, signs, inverse=True), x)


class BonsaiPrefill(unittest.TestCase):
    def test_mixed_batch_sizes_restore_geometry_before_each_hardware_launch(self):
        card = Card.__new__(Card)
        four, two = (11, 12, 13, 14), (21, 22, 23, 24)
        card.entries = {'layer': ({4: (104, four), 2: (102, two), 1: (101, None)}, 128, 128, None, 0)}
        card.geometry_regs = (1, 2, 3, 4)
        card.live_geometry = None
        card.int_reg = 20
        card.calls = card.launches = 0
        card.write = Mock()
        card.ue = Mock()
        card.ue.read_reg32.return_value = 2
        card.ue.is_queue_busy.return_value = False

        def read(device, addr, tensor, nbytes):
            tensor.zero_()
            return nbytes

        card.ue.dma_read.side_effect = read
        inputs = np.zeros((11, 128), dtype=np.uint16)
        output = card.project('layer', inputs)
        self.assertEqual(output.shape, inputs.shape)
        self.assertEqual((card.calls, card.launches), (11, 4))
        self.assertEqual([args.args[1].shape[0] for args in card.write.call_args_list], [4, 4, 2, 1])
        hardware = [c for c in card.ue.method_calls if c[0] in ('write_reg32', 'start_execute_from_dram')]
        expected = []
        for addr, update in [(104, four), (104, None), (102, two), (101, None)]:
            expected.append(call.write_reg32(card.int_reg, 0))
            if update:
                expected.extend(call.write_reg32(reg, value) for reg, value in zip(card.geometry_regs, update))
            expected.append(call.start_execute_from_dram(addr))
        self.assertEqual(hardware, expected)


class CardHardware(unittest.TestCase):
    def test_register_offsets_and_decoding_under_one_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "user")
            bar = bytearray(0x1000)
            struct.pack_into("=I", bar, 0x400, 0xaffbf11f)
            struct.pack_into("=I", bar, 0x4a0, 0x8430c654)
            path.write_bytes(bar)
            with patch.object(andromeda_hw_info, "_user_device", return_value=(path, 0x400)), \
                    patch("pcie_lock.disabled", return_value=False), patch("pcie_lock.inherited_holder", return_value=None), \
                    patch("pcie_lock.acquire", return_value=57) as acquire, patch("pcie_lock.release") as release, \
                    patch.object(hardware, "pci_device", return_value=("0000:02:00.0", "10ee:7024")):
                card, = hardware.Inventory().snapshot(["xdma11"])
        acquire.assert_called_once_with("xdma11", 0)
        release.assert_called_once_with("xdma11", 57)
        self.assertEqual((card["hw_info"], card["firmware"], card["status"]), ("0x8430c654", "0xaffbf11f", "live"))
        self.assertEqual((card["queue"], card["axi_bits"], card["cores"], card["lanes"], card["dram_gib"],
                          card["sram"], card["clock_mhz"]), (True, 256, 1, 128, 4, "full", 198.328125))

    def test_busy_cards_keep_only_the_same_pci_identity_and_report_bad_registers(self):
        inv = hardware.Inventory()
        with patch.object(hardware, "pci_device", return_value=("0000:03:00.0", "10ee:7024")) as pci, \
                patch.object(hardware, "probe_registers") as read:
            read.return_value = (0xaffbf11f, 0x8430c654)
            live = inv.read("xdma12")
            read.side_effect = BlockingIOError()
            self.assertEqual(inv.read("xdma12"), dict(live, status="busy"))
            pci.return_value = ("0000:04:00.0", "10ee:7024")
            self.assertNotIn("hw_info", inv.read("xdma12"))
            read.side_effect = None
            read.return_value = (1, 0)
            invalid = inv.read("xdma12")
            self.assertEqual((invalid["hw_info"], invalid["status"]), ("0x00000000", "invalid"))
            read.side_effect = FileNotFoundError()
            self.assertEqual(inv.read("xdma12")["status"], "unavailable")
            self.assertNotIn("xdma12", inv.last)


class BonsaiChat(unittest.TestCase):
    def test_registry_and_job_limits(self):
        group = bonsai_models.device_group("xdma11,xdma12,xdma13")
        for bad in ("xdma11,xdma12", "xdma11,xdma12,xdma12", "a,b,c", "xdma1,xdma2,xdma3,xdma4"):
            with self.assertRaises(argparse.ArgumentTypeError):
                bonsai_models.device_group(bad)
        handler = Mock()
        handler.board.bonsai_devices = group
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", BONSAI25_MODEL_DIR=tmp):
            Path(tmp, "config.json").write_text(json.dumps({"text_config": {"max_position_embeddings": 262144}}))
            for model, devices, context in (("bonsai", group[:1], 4096), ("bonsai8b", group[:1], 4096),
                                            ("bonsai25", group, 262144)):
                self.assertIn(model, unified_server.CHAT_MODELS)
                static = unified_server.chat_static(model, group)
                self.assertEqual((static["devices"], static["max_context"]), (devices, context))
                req = {"model": model, "messages": [{"role": "user", "content": "x" * 10000}]}
                unified_server.Handler._chat(handler, req)
                job = handler.board.submit.call_args.args[0]
                self.assertEqual((job.engines, job.max_new_tokens), (len(devices), context))
                unified_server.Handler._chat(handler, dict(req, max_new_tokens=context + 1))
                self.assertEqual(handler._json.call_args.args[1], 400)
            handler.board.bonsai_devices = ()
            unified_server.Handler._chat(handler, req)
            self.assertEqual(handler._json.call_args.args[1], 409)

    def test_streaming_template_and_limit(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        tok = Tokenizer(models.WordLevel({"user": 0, "assistant": 1, "Hello": 2, "<end>": 3}))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.add_special_tokens(["<end>"])
        chat = bonsai_models.Chat.__new__(bonsai_models.Chat)
        chat.status, chat.stop = Mock(), threading.Event()
        backend = chat.backend = SimpleNamespace(tokenizer=tok, chat=Mock(), context=4, eos={3})
        backend.chat.apply_chat_template.return_value = "user assistant"
        events = []
        def tokens(ids, limit, stop):
            self.assertEqual((ids, limit), ([0, 1], 2))
            yield 2
            self.assertEqual(events, ["Hello"])
            yield 3
        backend.tokens = tokens
        turns = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"},
                 {"role": "user", "content": "Again"}]
        result = chat.generate({"messages": turns, "max_new_tokens": 4}, lambda _, text: events.append(text))
        backend.chat.apply_chat_template.assert_called_once_with(turns, tokenize=False, add_generation_prompt=True,
                                                                 enable_thinking=False)
        self.assertEqual((result["text"], result["prompt_tokens"], result["generated_tokens"]), ("Hello", 2, 2))
        backend.context = 2
        with self.assertRaisesRegex(ValueError, "rendered prompt"):
            chat.generate({"messages": turns, "max_new_tokens": 2}, Mock())

    def test_long_prefill_uses_cache_once_per_block_and_clears_it_for_new_prompt(self):
        runtime = ThreeCardModel.__new__(ThreeCardModel)
        runtime.eos = {2}
        runtime.model = Mock()
        runtime.model.model.return_value.past_key_values = "prefix"
        logits = torch.tensor([[[0., 1., 0.]]])
        result = SimpleNamespace(logits=logits, past_key_values="answer")
        runtime.model.return_value = result
        stop = threading.Event()
        for _ in range(2):
            stream = runtime.tokens(list(range(129)), 3, stop)
            self.assertEqual(next(stream), 1)
            prefill = runtime.model.model.call_args.kwargs
            self.assertIsNone(prefill["past_key_values"])
            self.assertEqual(prefill["input_ids"].shape, (1, 128))
            self.assertEqual(runtime.model.call_args.kwargs["past_key_values"], "prefix")
            self.assertEqual(next(stream), 1)
            self.assertEqual(runtime.model.call_args.kwargs["past_key_values"], "answer")
            stop.set()
            self.assertEqual(list(stream), [])
            stop.clear()


if __name__ == "__main__":
    unittest.main()
