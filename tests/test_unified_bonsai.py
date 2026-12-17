import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import argparse
import struct
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch, call
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from models.bonsai25.cards import Cards, Exchange, VECTOR_BYTES
from models.bonsai25.model import CARDS, CONTEXT, VOCAB, ParallelModel, partition
from models.bonsai25.packing import pack_rows, hadamard

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models/unified_server"))
import andromeda_hw_info
import bonsai_models
import hardware
import unified_server


class BonsaiPacking(unittest.TestCase):
    def test_native_rows_match_affine_checkpoint(self):
        rng = np.random.default_rng(73)
        codes = rng.integers(0, 3, (640, 256), dtype=np.uint32)
        words = np.bitwise_or.reduce(codes.reshape(640, -1, 16) << (2 * np.arange(16, dtype=np.uint32)), axis=-1)
        scale = torch.tensor(rng.uniform(0.01, 0.3, (640, 2)), dtype=torch.float16)
        key = "language_model.linear"
        tensors = {key + ".weight": torch.from_numpy(words), key + ".scales": scale, key + ".biases": -scale}
        expected = (torch.from_numpy(codes.astype(np.int32)) - 1) * scale.float().repeat_interleave(128, 1)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "weights.safetensors"
            save_file(tensors, file)
            with safe_open(file, framework="pt") as weights:
                packed, hw_scale = pack_rows(weights, "linear", slice(0, 640))
        signed = self.unpack(packed)
        torch.testing.assert_close(signed * hw_scale.float().repeat_interleave(128, 1),
                                   expected.bfloat16().float(), rtol=0, atol=0)

    def unpack(self, packed):
        codes = torch.stack([(packed >> shift) & 3 for shift in (0, 2, 4, 6)], dim=-1).flatten(1).int()
        self.assertFalse((codes == 2).any())
        return torch.where(codes == 3, -1, codes)

    def test_hadamard_is_normalized_sylvester_matrix(self):
        data, scales = hadamard()
        h = self.unpack(data) * scales.float().repeat_interleave(128, 1)
        for i in (0, 1, 2, 511, 605, 1023):
            expected = torch.tensor([(-1) ** (i & j).bit_count() / 32 for j in range(1024)])
            torch.testing.assert_close(h[i], expected)
        x = torch.arange(1024).float()
        torch.testing.assert_close(h @ (h @ x), x)

    def test_column_shard_keeps_the_corresponding_scale_groups(self):
        key = "language_model.test"
        d = {key + ".weight": torch.full((2, 128), 0x55555555, dtype=torch.uint32),
             key + ".scales": torch.arange(32).reshape(2, 16).half()}
        d[key + ".biases"] = -d[key + ".scales"]
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "test.safetensors"
            save_file(d, file)
            with safe_open(file, framework="pt") as weights:
                w, scales = pack_rows(weights, "test", slice(0, 2), slice(1024, 2048))
        self.assertEqual(tuple(w.shape), (2, 256))
        torch.testing.assert_close(scales, d[key + ".scales"][:, 8:].bfloat16())


class BonsaiParallel(unittest.TestCase):
    def test_partitions_cover_complete_hadamard_blocks_and_balance_mlp(self):
        for blocks in (6, 17):
            totals = [0] * CARDS
            for layer in range(CARDS):
                offset = 0
                for rank in range(CARDS):
                    part = partition(blocks, rank, layer)
                    self.assertEqual(part.start, offset)
                    self.assertEqual(part.stop % 1024, 0)
                    totals[rank] += part.stop - part.start
                    offset = part.stop
                self.assertEqual(offset, blocks * 1024)
            self.assertEqual(totals, [blocks * 1024] * CARDS)

    def test_exchange_only_relays_peer_vectors(self):
        shared = bytearray(2 * CARDS * VECTOR_BYTES)
        barrier = threading.Barrier(CARDS, timeout=3)

        def worker(rank):
            transfer = Exchange(rank, shared, barrier)
            with tempfile.TemporaryDirectory() as tmp:
                src, dst = Path(tmp, "src"), Path(tmp, "dst")
                src.write_bytes(b"".join(bytes([i + rank]) * VECTOR_BYTES for i in range(9)))
                dst.touch()
                engine = Mock(c2h_device=src, h2c_device=dst)
                transfer.bind(engine)
                with transfer.reader, transfer.writer:
                    for i in range(9):
                        transfer.transfer(engine, i * VECTOR_BYTES, i * VECTOR_BYTES, embedding=(i == 0))
                return dst.read_bytes()

        with ThreadPoolExecutor(CARDS) as pool:
            for rank, writes in enumerate(pool.map(worker, range(CARDS))):
                expected = bytes(VECTOR_BYTES) + b"".join(bytes([i + 1 - rank]) * VECTOR_BYTES for i in range(1, 9))
                self.assertEqual(writes, expected)

    def test_short_transfers_fail_closed(self):
        x = Exchange(0, bytearray(4 * VECTOR_BYTES), Mock())
        x.reader = x.writer = Mock()
        with patch("os.pread", return_value=b""):
            with self.assertRaisesRegex(OSError, "Short FPGA read"):
                x.transfer(Mock(), 0, 0)
        with patch("os.pread", return_value=bytes(VECTOR_BYTES)), patch("os.pwrite", return_value=0):
            with self.assertRaisesRegex(OSError, "Short FPGA write"):
                x.transfer(Mock(), 0, 0)

    def test_prefill_decode_eos_and_cancel(self):
        model = ParallelModel.__new__(ParallelModel)
        model.context, model.eos = CONTEXT, {42}
        model.cards = Mock()
        model.cards.step.side_effect = [None, None, 41, 42]
        stop = threading.Event()
        self.assertEqual(list(model.tokens([8, 9, 10], 7, stop)), [41, 42])
        self.assertEqual(model.cards.step.call_args_list,
                         [call(8, 0, False), call(9, 1, False), call(10, 2, True), call(41, 3, True)])
        stop.set()
        self.assertEqual(list(model.tokens([1], 1, stop)), [])
        with self.assertRaises(ValueError):
            list(model.tokens([1], model.context, stop))

    def test_failure_aborts_other_cards_without_cpu_fallback(self):
        from models.bonsai25 import cards
        with patch.object(cards, "stage", create=True) as stage, patch.object(cards, "exchange", create=True) as ex:
            stage.step.side_effect = OSError("DMA")
            with self.assertRaisesRegex(OSError, "DMA"):
                cards._step(0, 1, True)
            ex.barrier.abort.assert_called_once()
        for invalid in (["a"], ["a", "a"], ["a", "b", "c"]):
            with self.assertRaises(ValueError):
                Cards(invalid, None, None)

    def test_capture_and_execute_boundaries_without_checkpoint_or_hardware(self):
        from models.bonsai25 import decoder
        from models.bonsai.backend import CaptureEngine

        if decoder.u.UE_VECTOR_SIZE != 128:
            self.skipTest("Requires the 128-lane INT2 compiler profile")

        class SyntheticStage(decoder.Stage):
            def weight(self, name, *shape):
                return torch.ones(shape)

            def matrix(self, path, k, n, *, rows=None, columns=None, embedding=False):
                if columns:
                    k = columns.stop - columns.start
                if rows:
                    n = sum(r.stop - r.start for r in rows)
                return self.alloc(n * k // 4), self.alloc(n * (128 if embedding else k // 64)), torch.ones(k), k, n

        cfg = {"rope_parameters": {"rope_theta": 10000000}, "num_hidden_layers": 4}
        for rank in range(CARDS):
            with contextlib.redirect_stdout(io.StringIO()):
                engine = CaptureEngine(dram_base=0, dram_bytes=1 << 32, params_dram_base=0x10000)
                stage = SyntheticStage(engine, rank, None, cfg)
            program = engine.setup_writes[decoder.PROGRAM]
            self.assertLessEqual(len(program) + decoder.PROGRAM, 1 << 32)
            self.assertEqual(len(stage.segments), 8)
            self.assertTrue(all(addr % 64 == 0 for addr, _ in stage.segments))
            stage.e, stage.execute, exchange = Mock(), Mock(), Mock()
            stage.e.read_reg32.return_value = 42
            for pos, logits in ((0, False), (4095, True), (CONTEXT - 1, True), (0, True)):
                stage.e.reset_mock()
                exchange.reset_mock()
                stage.execute.reset_mock()
                result, launches = stage.step(pos, 8, logits, exchange)
                final = logits and rank == CARDS - 1
                self.assertEqual(result, 42 if final else None)
                self.assertEqual(launches, 7 + int(logits) + int(rank == 0) + int(final))
                self.assertEqual(stage.execute.call_count, launches)
                self.assertEqual(exchange.transfer.call_count, 9 if logits else 7)
                self.assertEqual(stage.e.read_reg32.call_count, int(final))
                stage.e.dma_read.assert_not_called()
                self.assertEqual([(c.args[1], c.args[3]) for c in stage.e.dma_write.call_args_list],
                                 [(decoder.PROGRAM, 128)])

                def field(offset):
                    lo, hi = struct.unpack_from("<II", stage.header, offset + 4)
                    return (lo >> 22) | ((hi & 0x3fffff) << 10)
                self.assertEqual((field(0), field(32), field(64), field(96)),
                                 (8, pos, int(pos == 0), (pos // 128 + 1) * 128))
            with self.assertRaises(ValueError):
                stage.step(CONTEXT, 8, True, exchange)
            if rank == CARDS - 1:
                stage.e.read_reg32.return_value = VOCAB
                with self.assertRaises(RuntimeError):
                    stage.step(0, 8, True, exchange)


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
        group = bonsai_models.device_group("xdma11,xdma12")
        self.assertEqual(group, ("xdma11", "xdma12"))
        self.assertNotIn("bonsai25_2", unified_server.CHAT_MODELS)
        self.assertIn("(2 cards)", unified_server.CHAT_MODELS["bonsai25"]["title"])
        for bad in ("xdma11", "xdma11,xdma11", "xdma11,xdma12,xdma13", "a,b,c", "xdma1,xdma2,xdma3,xdma4"):
            with self.assertRaises(argparse.ArgumentTypeError):
                bonsai_models.device_group(bad)
        board = unified_server.Board.__new__(unified_server.Board)
        board.bonsai_devices = group
        self.assertEqual(board.hardware_devices("bonsai25"), group)
        with patch("models.bonsai25.model.ParallelModel") as model, patch.object(Path, "is_file", return_value=True):
            chat = bonsai_models.Chat("bonsai25", group, threading.Event(), Mock())
            self.assertEqual(chat.devices, list(group[:2]))
            self.assertEqual(model.call_args.args[1], group[:2])
            for invalid in (group[:1], group + ("xdma13",)):
                with self.assertRaises(ValueError):
                    bonsai_models.Chat("bonsai25", invalid, threading.Event(), Mock())
        handler = Mock()
        handler.board.bonsai_devices = group
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", BONSAI25_MODEL_DIR=tmp):
            Path(tmp, "config.json").write_text(json.dumps({"text_config": {"max_position_embeddings": 262144}}))
            for model, devices, context in (("bonsai", group[:1], 4096), ("bonsai8b", group[:1], 4096),
                                            ("bonsai25", group, CONTEXT)):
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


if __name__ == "__main__":
    unittest.main()
