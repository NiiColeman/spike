import json
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock

from aiohttp.test_utils import make_mocked_request
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from spike.api import application
from spike.service import Service


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        vocab = {s: i for i, s in enumerate(["<unk>", "<eos>", "debug", "code", "a", "b", "c", "d"])}
        raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>")
        tok.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}"
        tok.save_pretrained(folder.name)
        cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                          num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=1,
                          max_position_embeddings=32, eos_token_id=1, bos_token_id=0)
        Qwen2ForCausalLM(cfg).save_pretrained(folder.name)
        base = dict(path=folder.name, context=16, slots=1, dtype="float32", devices=["cpu"])
        service = Service({"cpu_threads": 1, "models": [
            dict(base, id="general", specialties={"general": 0.6}),
            dict(base, id="coder", specialties={"code": 0.7}, devices=["cpu", "cpu"])]}, ":memory:")
        self.service = service
        self.app = application(service)
        self.app.freeze()
        await self.app.startup()
        self.addAsyncCleanup(self.app.cleanup)
        self.body = {"messages": [{"role": "user", "content": "debug code"}],
                     "max_tokens": 2, "user": "alice"}

    async def post(self, path, body):
        payload = Mock()
        payload.readany = AsyncMock(side_effect=[json.dumps(body).encode(), b""])
        request = make_mocked_request("POST", "/v1/" + path, app=self.app, payload=payload,
                                      headers={"Content-Type": "application/json"})
        response = await self.app._handle(request)
        return request, response

    async def test_comparison_changes_future_routing(self):
        async def route(user):
            _, reply = await self.post("chat/completions", dict(self.body, user=user))
            return json.loads(reply.text)["model"]
        self.assertEqual(await route("alice"), "coder")
        _, reply = await self.post("comparisons", self.body)
        pair = json.loads(reply.text)
        self.assertEqual(set(pair), {"comparison_id", "a", "b"})
        a, b = self.service.router.db.execute("SELECT a,b FROM comparisons WHERE id=?",
                                               (pair["comparison_id"],)).fetchone()
        vote = {"comparison_id": pair["comparison_id"], "user": "alice",
                "winner": "a" if a == "general" else "b"}
        for changed in [True, False]:
            _, reply = await self.post("feedback", vote)
            self.assertEqual(json.loads(reply.text), {"updated": changed})
        self.assertEqual(await route("alice"), "general")
        self.assertEqual(await route("bob"), "coder")

    async def test_replica_dispatch_stream_and_bad_input(self):
        first = self.service.generate(self.body["messages"], "", 2, "coder")
        second = self.service.generate(self.body["messages"], "", 2, "coder")
        replicas = self.service.experts["coder"].replicas
        self.assertIs(replicas[0].waiting[0], first.job)
        self.assertIs(replicas[1].waiting[0], second.job)
        first.job.cancelled = second.job.cancelled = True
        req, reply = await self.post("chat/completions", dict(self.body, stream=True))
        frames = [c.args[0] for c in req.writer.write.call_args_list]
        self.assertEqual(reply.status, 200)
        self.assertEqual(frames[-1], b"data: [DONE]\n\n")
        events = [json.loads(frame[6:].strip()) for frame in frames[:-1]]
        self.assertIn(events[-1]["choices"][0]["finish_reason"], {"stop", "length"})
        for invalid in [dict(self.body, max_tokens=50), dict(self.body, model="missing"),
                        dict(self.body, temperature=1)]:
            _, reply = await self.post("chat/completions", invalid)
            self.assertEqual(reply.status, 400)
