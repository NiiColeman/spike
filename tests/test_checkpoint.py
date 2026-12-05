import io
import json
import sys
from contextlib import redirect_stdout
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from spike.__main__ import main
from spike.checkpoint import prepare
from spike.model import Qwen2
from spike.sparse import SparseFFN, calibrate


class PreparedCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.pack = self.root / "prepared"
        torch.manual_seed(29)
        torch.set_num_threads(1)
        cfg = Qwen2Config(vocab_size=51, hidden_size=16, intermediate_size=32,
                          num_attention_heads=4, num_key_value_heads=2,
                          num_hidden_layers=2, max_position_embeddings=32, tie_word_embeddings=False)
        self.reference = Qwen2ForCausalLM(cfg).eval()
        self.reference.save_pretrained(self.source, max_shard_size="4KB")
        (self.source / "chat_template.jinja").write_text("template")

    def model(self, path, **options):
        return Qwen2(path, "cpu", torch.float32, 2, 32, **options)

    def test_sharded_roundtrip_prefused_and_atomic_failure(self):
        prepare(self.source, self.pack)
        model = self.model(self.pack)
        with torch.inference_mode():
            expected = self.reference(torch.tensor([[1, 21, 14]])).logits[0, -1]
            actual = model.logits([[1, 21, 14]], [0], [0])[0]
            torch.testing.assert_close(actual, expected)
        self.assertEqual((self.pack / "chat_template.jinja").read_text(), "template")
        with self.assertRaisesRegex(ValueError, "calibration"):
            self.model(self.pack, sparse_decode=True)
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.pack)
        broken = self.root / "failed"
        with patch("spike.checkpoint.save_file", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                prepare(self.source, broken)
        self.assertFalse(broken.exists())

    def test_calibrated_decode_matches_selected_neurons_and_prefill_stays_dense(self):
        samples = self.root / "samples.jsonl"
        samples.write_text("[1, 6, 9]\n[12, 4]\n")
        profiles = calibrate(self.source, samples, 0.25, 0.125, 16)
        prepare(self.source, self.pack, profiles)
        dense = self.model(self.pack)
        profiled = self.model(self.pack, sparse_decode=True, cold_ffn_on_cpu=True)
        args = ([[1, 2], [3, 5]], [0, 1], [0, 0])
        torch.testing.assert_close(profiled.logits(*args), dense.logits(*args), rtol=0, atol=0)
        batch = ([[6], [7]], [0, 1], [2, 2])
        torch.testing.assert_close(profiled.logits(*batch, decode=True), dense.logits(*batch), rtol=0, atol=0)
        x = torch.linspace(-1., 1., 16).view(1, 1, -1)
        for i, block in enumerate(profiled.blocks):
            up, down = block[-2:]
            gate, value = F.linear(x, up).chunk(2, dim=-1)
            acts = F.silu(gate) * value
            ranking = profiles[i].activity.argsort(descending=True, stable=True)
            hot, candidates = ranking[:8], ranking[8:]
            cold = candidates[acts.flatten()[candidates].abs().topk(4).indices]
            chosen = torch.cat([hot, cold])
            reference = F.linear(acts[..., chosen], down[:, chosen])
            torch.testing.assert_close(profiled.sparse[i](x, up, down), reference)
        with patch.object(type(profiled.sparse[0]), "__call__", autospec=True,
                          side_effect=type(profiled.sparse[0]).__call__) as sparse:
            self.assertEqual(len(profiled.decode_step([[8]], [0], [3])), 1)
            self.assertEqual(sparse.call_count, len(profiled.blocks))

    def test_prepare_in_serving_dtype(self):
        prepare(self.source, self.pack, dtype=torch.bfloat16)
        with safe_open(self.pack / "shared.safetensors", framework="pt") as f:
            self.assertEqual(f.get_tensor("embedding").dtype, torch.bfloat16)
        manifest = self.pack / "spike_checkpoint.json"
        manifest.write_text(json.dumps({"format": "unknown"}))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.model(self.pack)

    def test_prepare_and_generate_via_cli(self):
        vocab = {f"word{i}": i for i in range(3, 51)}
        vocab.update({"<unk>": 0, "x": 1, "<eos>": 2})
        raw = Tokenizer(models.BPE(vocab, merges=[], unk_token="<unk>"))
        raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>")
        tok.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
        tok.save_pretrained(self.source)
        samples = self.root / "ids.jsonl"
        samples.write_text("[1, 2, 3]\n")
        with patch.object(sys, "argv", ["spike", "--checkpoint", str(self.source), "prepare",
                                        str(self.pack), "--calibration", str(samples)]):
            main()
        with patch.object(sys, "argv", ["spike", "--checkpoint", str(self.pack), "--sparse-decode",
                                        "--db", ":memory:", "chat", "x", "--max-tokens", "2"]):
            with redirect_stdout(io.StringIO()), patch.object(
                    SparseFFN, "__call__", autospec=True, side_effect=SparseFFN.__call__) as sparse:
                main()
            self.assertEqual(sparse.call_count, 2)
