import asyncio
import json
import math
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from transformers import AutoTokenizer, TextStreamer

from .engine import Busy, Replica
from .backends import context_limit, load_decoder
from .router import Router, task_for


class Expert:
    def __init__(self, path, system, replicas):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.system, self.replicas = system, replicas

    def submit(self, messages, limit):
        if self.system:
            messages = [dict(m) for m in messages]
            if messages[0]["role"] == "system":
                messages[0]["content"] = self.system + "\n" + messages[0]["content"]
            else:
                messages.insert(0, {"role": "system", "content": self.system})
        if self.tokenizer.chat_template:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompt = self.tokenizer.encode(text, add_special_tokens=False)
        elif len(messages) == 1 and messages[0]["role"] == "user":
            prompt = self.tokenizer.encode(messages[0]["content"], add_special_tokens=True)
        else:
            raise ValueError("This checkpoint needs a chat template for system or multi-turn messages")
        candidates = [r for r in self.replicas if len(prompt) + limit <= r.context]
        if not candidates:
            raise ValueError("Prompt plus max_tokens exceeds context")
        for r in sorted(candidates, key=lambda r: r.load):
            try:
                return r.submit(prompt, limit)
            except Busy:
                continue
        raise Busy("All matching replicas are busy")


class _TextStream(TextStreamer):
    """Keep tokenizer context for SentencePiece, WordPiece and other non-byte decoders."""
    def on_finalized_text(self, text, stream_end=False):
        self.text += text


class Generation:
    def __init__(self, model, tokenizer, job):
        self.model, self.tokenizer, self.job = model, tokenizer, job
        self.id = "chatcmpl-" + secrets.token_hex(12)
        self.count = 0

    async def pieces(self):
        pending = []
        decoder = getattr(getattr(self.tokenizer, "backend_tokenizer", None), "decoder", None)
        stream = None
        if type(decoder).__name__ != "ByteLevel":
            stream = _TextStream(self.tokenizer, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        try:
            while True:
                event = await self.job.events.get()
                if isinstance(event, Exception):
                    raise event
                token, reason = event
                self.count += 1
                if stream is not None:
                    stream.text = ""
                    stream.put(torch.tensor([token]))
                    if reason:
                        stream.end()
                    if stream.text or reason:
                        yield stream.text, reason
                    if reason:
                        return
                    continue
                pending.append(token)
                text = self.tokenizer.decode(pending, skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)
                # Byte-level BPE can split one Unicode scalar across token boundaries.
                if text.endswith("\ufffd") and not reason:
                    continue
                pending.clear()
                yield text, reason
                if reason:
                    return
        finally:
            self.job.cancelled = True

    async def collect(self):
        chunks = []
        async for part, reason in self.pieces():
            chunks.append(part)
        return "".join(chunks), reason


class Service:
    def __init__(self, config, db):
        self.experts, skills = {}, {}
        torch.set_num_threads(config.get("cpu_threads", 4))
        for spec in config["models"]:
            name = spec["id"]
            if not isinstance(name, str) or not name or name == "auto" or name in skills:
                raise ValueError("Model ids must be unique and cannot be auto")
            scores = spec["specialties"]
            if not all(isinstance(s, (int, float)) and math.isfinite(s) for s in scores.values()):
                raise ValueError("Specialty scores must be finite numbers")
            skills[name] = scores
            path = Path(spec["path"]).expanduser()
            generation = path / "generation_config.json"
            c = json.loads((path / "config.json").read_text())
            g = json.loads(generation.read_text()) if generation.exists() else {}
            eos = g.get("eos_token_id", c.get("eos_token_id"))
            eos = eos if isinstance(eos, list) else ([] if eos is None else [eos])
            replicas = []
            for device in spec["devices"]:
                slots = spec.get("slots", 4)
                context = spec.get("context", min(2048, context_limit(c) or 2048))
                dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
                         "float16": torch.float16}[spec.get("dtype", "bfloat16")]
                sparse = spec.get("sparse_decode", False)
                cpu_cold = spec.get("cold_ffn_on_cpu", False)
                if type(sparse) is not bool or type(cpu_cold) is not bool:
                    raise ValueError("sparse_decode and cold_ffn_on_cpu must be booleans")
                model = load_decoder(path, device, dtype, slots, context, backend=spec.get("backend", "auto"),
                                     sparse_decode=sparse, cold_ffn_on_cpu=cpu_cold)
                replicas.append(Replica(model, eos,
                                        slots, context, spec.get("token_budget", 128),
                                        spec.get("prefill_chunk", 32), spec.get("queue_limit", 32)))
            if not replicas:
                raise ValueError(f"No devices for {name}")
            self.experts[name] = Expert(path, spec.get("system_prompt", ""), replicas)
        if not skills:
            raise ValueError("Configure at least one model")
        self.router = Router(db, skills)

    @asynccontextmanager
    async def running(self, *, inline=False):
        workers = [asyncio.create_task(r.run(inline=inline)) for e in self.experts.values() for r in e.replicas]
        try:
            yield self
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            self.router.db.close()

    def generate(self, messages, user, limit, model="auto"):
        task = task_for(next(m["content"] for m in reversed(messages) if m["role"] == "user"))
        order = self.router.rank(user, task) if model == "auto" else [model]
        busy = False
        for name in order:
            if name not in self.experts:
                raise ValueError("Unknown model")
            expert = self.experts[name]
            try:
                job = expert.submit(messages, limit)
            except Busy:
                busy = True
                continue
            except ValueError:
                if len(order) == 1:
                    raise
                continue
            return Generation(name, expert.tokenizer, job)
        if busy:
            raise Busy("All eligible replicas are busy")
        raise ValueError("No eligible expert can serve this prompt")

    async def compare(self, messages, user, limit):
        task = task_for(next(m["content"] for m in reversed(messages) if m["role"] == "user"))
        ranked = self.router.rank(user, task)
        if len(ranked) < 2:
            raise ValueError("Comparison requires at least two configured experts")
        # Explore challengers and randomize which answer is shown first.
        challengers = ranked[1:]
        secrets.SystemRandom().shuffle(challengers)
        runs = []
        busy = False
        try:
            for name in [ranked[0], *challengers]:
                try:
                    runs.append(self.generate(messages, user, limit, name))
                except Busy:
                    busy = True
                except ValueError:
                    continue
                if len(runs) == 2:
                    break
            if len(runs) < 2:
                if busy:
                    raise Busy("Comparison needs two available experts")
                raise ValueError("Comparison needs two experts with sufficient context")
            if secrets.randbelow(2):
                runs.reverse()
            async with asyncio.TaskGroup() as group:
                answers = [group.create_task(r.collect()) for r in runs]
        finally:
            for run in runs:
                run.job.cancelled = True
        ident = self.router.comparison(user, task, runs[0].model, runs[1].model)
        return {"comparison_id": ident, "a": answers[0].result()[0], "b": answers[1].result()[0]}
