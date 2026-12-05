import asyncio
from collections import deque
from dataclasses import dataclass, field


class Busy(Exception):
    pass


@dataclass(eq=False)
class Job:
    prompt: list[int]
    limit: int
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    cursor: int = 0
    generated: list[int] = field(default_factory=list)
    cancelled: bool = False


class Replica:
    """One event-loop scheduler and one forward pass in flight per model replica."""
    def __init__(self, model, eos, slots, context, budget, chunk, queue_limit):
        if min(slots, context, chunk, queue_limit) < 1 or budget < slots:
            raise ValueError("Positive capacities and a token budget >= slots are required")
        self.model, self.eos = model, set(eos)
        self.release = getattr(model, "release", lambda slot: None)
        self.slots, self.context = slots, context
        self.budget, self.chunk, self.queue_limit = budget, chunk, queue_limit
        self.waiting = deque()
        self.active = {}
        self.wake = asyncio.Event()
        self.failure = None
        self.steps = self.tokens = self.peak_batch = 0

    @property
    def load(self):
        return sum(len(j.prompt) - j.cursor + j.limit - len(j.generated)
                   for j in (*self.waiting, *self.active.values()) if not j.cancelled)

    def submit(self, prompt, limit):
        if not prompt or limit < 1 or len(prompt) + limit > self.context:
            raise ValueError("Prompt plus max_tokens exceeds the replica context or is empty")
        if self.failure or len(self.waiting) + len(self.active) >= self.slots + self.queue_limit:
            raise Busy("Replica unavailable or queue full")
        job = Job(prompt, limit)
        self.waiting.append(job)
        self.wake.set()
        return job

    async def run(self, *, inline=False):
        while True:
            if not self.waiting and not self.active:
                self.wake.clear()
                await self.wake.wait()
            for s in list(self.active):
                if self.active[s].cancelled:
                    self.release(s)
                    del self.active[s]
            for s in range(self.slots):
                while self.waiting and self.waiting[0].cancelled:
                    self.waiting.popleft()
                if self.waiting and s not in self.active:
                    self.active[s] = self.waiting.popleft()
            if not self.active:
                continue
            rows, slots, starts = [], [], []
            left = self.budget
            # Reserve one token for each decoder. Rotate prefills at chunk boundaries.
            order = sorted(self.active, key=lambda s: not self.active[s].generated)
            for s in order:
                if not left:
                    break
                j = self.active[s]
                if j.generated:
                    start = len(j.prompt) + len(j.generated) - 1
                    row = j.generated[-1:]
                else:
                    start = j.cursor
                    row = j.prompt[start:start + min(left, self.chunk)]
                rows.append(row)
                starts.append(start)
                slots.append(s)
                left -= len(row)
            try:
                step = self.model.step
                if len(slots) == 1 and self.active[slots[0]].generated:
                    step = getattr(self.model, "decode_step", step)
                if inline:
                    next_tokens = step(rows, slots, starts)
                    await asyncio.sleep(0)
                else:
                    next_tokens = await asyncio.to_thread(step, rows, slots, starts)
            except Exception as exc:
                self.failure = exc
                for j in (*self.active.values(), *self.waiting):
                    j.events.put_nowait(RuntimeError("Model forward pass failed"))
                for slot in self.active:
                    self.release(slot)
                self.active.clear()
                self.waiting.clear()
                import logging
                logging.exception("Replica stopped after model error")
                return
            self.steps += 1
            self.tokens += sum(map(len, rows))
            self.peak_batch = max(self.peak_batch, len(rows))
            for s, row, token in zip(slots, rows, next_tokens):
                j = self.active.pop(s)
                if j.cancelled:
                    self.release(s)
                    continue
                if j.cursor < len(j.prompt):
                    j.cursor += len(row)
                if j.cursor == len(j.prompt):
                    j.generated.append(token)
                    reason = ("stop" if token in self.eos else
                              "length" if len(j.generated) >= j.limit else None)
                    j.events.put_nowait((token, reason))
                    if reason:
                        self.release(s)
                        continue
                self.active[s] = j
