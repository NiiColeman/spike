import asyncio
import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM,
                          PreTrainedTokenizerFast)

from spike.backends import TransformersDecoder, load_decoder
from spike.checkpoint import prepare
from spike.model import RotaryDecoder
from spike.service import Service
from spike.sparse import calibrate


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        torch.manual_seed(31)
        torch.set_num_threads(1)
        self.llama = self.root / "llama"
        self.gpt = self.root / "gpt"
        self.llama_config = dict(vocab_size=43, hidden_size=24, intermediate_size=40,
                                 num_hidden_layers=2, num_attention_heads=4,
                                 num_key_value_heads=2, max_position_embeddings=32)
        self.llama_ref = LlamaForCausalLM(LlamaConfig(**self.llama_config)).eval()
        self.gpt_ref = GPT2LMHeadModel(GPT2Config(vocab_size=43, n_positions=32, n_embd=24,
                                                   n_head=4, n_layer=2, bos_token_id=0, eos_token_id=1)).eval()
        self.llama_ref.save_pretrained(self.llama)
        self.gpt_ref.save_pretrained(self.gpt)

    @torch.inference_mode()
    def check_logits(self, decoder, reference):
        for rows, slots, starts, histories in [
            ([[1, 4], [9]], [0, 1], [0, 0], [[1, 4], [9]]),
            ([[2], [6, 8]], [1, 0], [1, 2], [[9, 2], [1, 4, 6, 8]]),
            ([[7]], [0], [0], [[7]]),
        ]:
            for got, history in zip(decoder.logits(rows, slots, starts), histories):
                expected = reference(torch.tensor([history])).logits[0, -1]
                torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-5)

    def test_native_llama_and_prepared_profile(self):
        def load(path, **opts):
            return load_decoder(path, "cpu", torch.float32, 2, 32, **opts)
        native = load(self.llama)
        self.assertIsInstance(native, RotaryDecoder)
        self.check_logits(native, self.llama_ref)
        samples = self.root / "tokens.jsonl"
        samples.write_text("[1, 4, 2, 3]\n")
        packed = self.root / "packed"
        prepare(self.llama, packed, calibrate(self.llama, samples, .25, .125, 4))
        sparse = load(packed, sparse_decode=True)
        self.check_logits(sparse, self.llama_ref)
        self.assertEqual(len(sparse.decode_step([[3]], [0], [1])), 1)
        with self.assertRaisesRegex(ValueError, "native backend"):
            load(packed, backend="transformers")

    def test_fallback_cache_slots_and_unsupported_native_options(self):
        generic = load_decoder(self.gpt, "cpu", torch.float32, 2, 32)
        self.assertIsInstance(generic, TransformersDecoder)
        self.check_logits(generic, self.gpt_ref)
        for opts in ({"backend": "native"}, {"sparse_decode": True}):
            with self.assertRaisesRegex(ValueError, "native"):
                load_decoder(self.gpt, "cpu", torch.float32, 2, 32, **opts)
        with self.assertRaisesRegex(ValueError, "native"):
            prepare(self.gpt, self.root / "bad")
        with self.assertRaisesRegex(ValueError, "limit"):
            load_decoder(self.gpt, "cpu", torch.float32, 2, 33)

    def test_llama_variant_delegates_to_transformers(self):
        path = self.root / "biased"
        ref = LlamaForCausalLM(LlamaConfig(**self.llama_config, mlp_bias=True)).eval()
        ref.save_pretrained(path)
        decoder = load_decoder(path, "cpu", torch.float32, 2, 32)
        self.assertIsInstance(decoder, TransformersDecoder)
        self.check_logits(decoder, ref)

    def test_mixed_family_routing_and_cache_release(self):
        vocab = {chr(65+i): i for i in range(43)}
        raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok = PreTrainedTokenizerFast(tokenizer_object=raw)
        # A base GPT checkpoint receives plain text on the single-user chat path.
        tok.save_pretrained(self.gpt)
        tok.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        tok.save_pretrained(self.llama)
        base = dict(devices=["cpu"], dtype="float32", slots=1, prefill_chunk=1)
        service = Service({"models": [
            dict(base, id="gpt", path=self.gpt, specialties={"general": 1}),
            dict(base, id="llama", path=self.llama, specialties={"code": 2}),
        ]}, ":memory:")
        async def run():
            async with service.running(inline=True):
                for prompt, expected in [("ABC", "gpt"), ("code ABC", "llama")]:
                    generation = service.generate([{"role": "user", "content": prompt}], "", 2)
                    self.assertEqual(generation.model, expected)
                    text, _ = await generation.collect()
                    decoded = generation.tokenizer.decode(generation.job.generated, skip_special_tokens=True,
                                                          clean_up_tokenization_spaces=False)
                    self.assertEqual(text, decoded)
                generic = service.experts["gpt"].replicas[0].model
                self.assertEqual(generic.cache, [None])
        asyncio.run(run())
