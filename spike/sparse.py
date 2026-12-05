"""Profiled hot FFN neurons and input-dependent cold selection for native SiLU decoders."""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


class Profile:
    def __init__(self, hidden, intermediate, hot_fraction, cold_fraction, features):
        if not (0 < hot_fraction < 1 and 0 <= cold_fraction < 1
                and hot_fraction + cold_fraction < 1 and features > 0):
            raise ValueError("Hot and cold fractions must leave some neurons unselected")
        self.hot = max(1, math.floor(intermediate * hot_fraction))
        self.cold = math.floor(intermediate * cold_fraction)
        self.features = min(features, hidden)
        self.activity = torch.zeros(intermediate)
        self.energy = torch.zeros(hidden)

    def observe(self, x, activated):
        # Accumulate on the offline CPU calibration pass only.
        self.activity += activated.float().abs().reshape(-1, self.activity.numel()).sum(0)
        self.energy += x.float().square().reshape(-1, self.energy.numel()).sum(0)

    def pack(self, gate_up, down):
        gate, value = gate_up.chunk(2)
        ranking = self.activity.argsort(descending=True, stable=True)
        hot, cold = ranking[:self.hot], ranking[self.hot:]
        dims = self.energy.topk(self.features).indices
        return {
            "sparse_hot_up": torch.cat([gate[hot], value[hot]]),
            "sparse_hot_down": down.index_select(1, hot),
            "sparse_cold_ids": cold.contiguous(),
            "sparse_dims": dims,
            "sparse_predictor": torch.cat([gate[:, dims][cold], value[:, dims][cold]]),
            "sparse_take": torch.tensor([self.cold]),
        }


def calibrate(path, samples, hot, cold, features):
    from .architecture import require_native
    from .model import RotaryDecoder

    config = json.loads((path / "config.json").read_text())
    require_native(config)
    context = min(2048, config["max_position_embeddings"])
    model = RotaryDecoder(path, "cpu", torch.float32, 1, context)
    profiles = [Profile(config["hidden_size"], config["intermediate_size"], hot, cold, features)
                for _ in model.blocks]
    seen = False
    with Path(samples).open() as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            ids = json.loads(line)
            if (not isinstance(ids, list) or not 1 <= len(ids) <= context
                    or any(type(t) is not int or not 0 <= t < config["vocab_size"] for t in ids)):
                raise ValueError(f"Expected 1..{context} valid token ids on calibration line {i}")
            for start in range(0, len(ids), 64):
                model.logits([ids[start:start+64]], [0], [start], observe=profiles)
            seen = True
    if not seen:
        raise ValueError("Calibration requires at least one token sequence")
    return profiles


class SparseFFN:
    def __init__(self, group, transfer, cpu_cold):
        self.hot_up = transfer.copy(group["sparse_hot_up"])
        self.hot_down = transfer.copy(group["sparse_hot_down"])
        self.dims = transfer.copy(group["sparse_dims"], cpu=cpu_cold)
        self.predictor = transfer.copy(group["sparse_predictor"], cpu=cpu_cold)
        self.ids = transfer.copy(group["sparse_cold_ids"], cpu=cpu_cold)
        self.take = int(group["sparse_take"].item())

    def __call__(self, x, gate_up, down):
        gate, value = F.linear(x, self.hot_up).chunk(2, dim=-1)
        result = F.linear(F.silu(gate) * value, self.hot_down)
        if self.take:
            # Called only for a single decoding sequence: no batch-wide union of candidates.
            local = x.to(gate_up.device)
            pg, pv = F.linear(local.index_select(-1, self.dims), self.predictor).chunk(2, dim=-1)
            picked = (F.silu(pg) * pv).abs().flatten().topk(self.take).indices
            idx = self.ids.index_select(0, picked)
            gate, value = gate_up.chunk(2)
            a = F.linear(local, gate.index_select(0, idx))
            b = F.linear(local, value.index_select(0, idx))
            result = result + F.linear(F.silu(a) * b, down.index_select(1, idx)).to(x.device)
        return result
