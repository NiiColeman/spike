import asyncio
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from spike.engine import Busy, Replica
from spike.model import Qwen2
from spike.router import Router, task_for


class DecoderTests(unittest.TestCase):
    def test_reference_logits_mixed_lengths_and_slot_reuse(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        config = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64,
                             num_attention_heads=4, num_key_value_heads=2,
                             num_hidden_layers=2, max_position_embeddings=32, tie_word_embeddings=True,
                             eos_token_id=2, bos_token_id=1)
        ref = Qwen2ForCausalLM(config).eval()
        with tempfile.TemporaryDirectory() as path, torch.inference_mode():
            ref.save_pretrained(path)
            native = Qwen2(path, "cpu", torch.float32, 3, 32)
            def compare(chunks, slots, starts, histories):
                actual = native.logits(chunks, slots, starts)
                for logits, full in zip(actual, histories):
                    expected = ref(torch.tensor([full])).logits[0, -1]
                    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)
            compare([[1, 2, 3], [4]], [2, 0], [0, 0], [[1, 2, 3], [4]])
            compare([[5], [6, 7]], [0, 2], [1, 3], [[4, 5], [1, 2, 3, 6, 7]])
            compare([[12], [8]], [2, 0], [0, 2], [[12], [4, 5, 8]])


class RouterTests(unittest.TestCase):
    def test_preferences_persist_and_are_scoped(self):
        models = {"coder": {"code": 1}, "general": {"code": 0.8}}
        self.assertEqual(task_for("debug Python code"), "code")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "db"
            r = Router(path, models)
            key = r.comparison("alice", "code", "coder", "general")
            with self.assertRaises(KeyError):
                r.feedback(key, "bob", "b")
            self.assertTrue(r.feedback(key, "alice", "b"))
            self.assertFalse(r.feedback(key, "alice", "b"))
            with self.assertRaises(ValueError):
                r.feedback(key, "alice", "a")
            r.db.close()
            r = Router(path, models)
            self.assertEqual(r.rank("alice", "code")[0], "general")
            self.assertEqual(r.rank("bob", "code")[0], "coder")
            self.assertEqual(r.offsets("alice", "writing"), {})
            r.db.close()


class SchedulerTests(unittest.IsolatedAsyncioTestCase):
    async def test_batch_chunk_cancel_and_admit(self):
        class LastPlusOne:
            def __init__(self):
                self.calls = []
            def step(self, rows, slots, starts):
                self.calls.append((rows, slots, starts))
                return [r[-1] + 1 for r in rows]

        model = LastPlusOne()
        r = Replica(model, [9], slots=2, context=16, budget=3, chunk=2, queue_limit=2)
        a = r.submit([1, 2, 3], 3)
        b = r.submit([8], 4)
        c = r.submit([3], 1)
        c.cancelled = True
        d = r.submit([4], 1)
        with self.assertRaises(Busy):
            r.submit([5], 1)
        worker = asyncio.create_task(r.run())
        try:
            self.assertEqual(await asyncio.wait_for(b.events.get(), 5), (9, "stop"))
            self.assertEqual(await asyncio.wait_for(d.events.get(), 5), (5, "length"))
            for expected in [(4, None), (5, None), (6, "length")]:
                self.assertEqual(await asyncio.wait_for(a.events.get(), 5), expected)
            self.assertEqual(r.peak_batch, 2)
            self.assertTrue(all(sum(map(len, rows)) <= 3 for rows, _, _ in model.calls))
            self.assertTrue(c.events.empty())
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
