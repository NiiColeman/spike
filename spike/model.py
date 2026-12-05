"""Native rotary decoder with fixed KV slots, chunked prefill and batched decode."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from .architecture import require_native
from .checkpoint import BLOCK, MANIFEST, WeightTransfer, original_groups, packed_groups
from .sparse import SparseFFN


class RotaryDecoder:
    def __init__(self, path, device, dtype, slots, context, *, sparse_decode=False, cold_ffn_on_cpu=False):
        self.device = torch.device(device)
        path = Path(path)
        c = json.loads((path / "config.json").read_text())
        require_native(c)
        rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
        if context > c["max_position_embeddings"]:
            raise ValueError("Requested context exceeds the model context length")
        self.heads = c["num_attention_heads"]
        self.kv_heads = c.get("num_key_value_heads") or self.heads
        self.dim = c.get("head_dim") or c["hidden_size"] // self.heads
        self.eps = c["rms_norm_eps"]
        self.layers = c["num_hidden_layers"]
        packed = (path / MANIFEST).is_file()
        if sparse_decode and not packed:
            raise ValueError("Sparse decode requires a prepared, calibrated checkpoint")
        if cold_ffn_on_cpu and not sparse_decode:
            raise ValueError("Cold FFN placement requires sparse decode")
        groups = (packed_groups(path, self.layers, sparse_decode, c["model_type"]) if packed
                  else original_groups(path, self.layers, qkv_bias=c["model_type"] == "qwen2"))
        self.blocks, self.sparse = [], []
        transfer = WeightTransfer(self.device, dtype, staged=packed)
        try:
            shared = next(groups)
            self.embedding = transfer.copy(shared["embedding"])
            self.final_norm = transfer.copy(shared["norm"])
            if "output" in shared:
                self.output = transfer.copy(shared["output"])
            elif c.get("tie_word_embeddings"):
                self.output = self.embedding
            else:
                raise ValueError("Missing untied language model head")
            for group in groups:
                self.blocks.append(tuple(transfer.copy(group[k], cpu=cold_ffn_on_cpu and k in {"gate_up", "down"})
                                         if k != "qkv_bias" or c["model_type"] == "qwen2" else None
                                         for k in BLOCK))
                if sparse_decode:
                    self.sparse.append(SparseFFN(group, transfer, cold_ffn_on_cpu))
        finally:
            transfer.finish()
            groups.close()
        # Only the fixed slots own cache storage. Reusing a slot starts at position zero.
        shape = (self.layers, slots, context, self.kv_heads, self.dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        inv = rope.get("rope_theta", c.get("rope_theta", 10000.)) ** (
            -torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim)
        angles = torch.outer(torch.arange(context, device=device).float(), inv).repeat(1, 2)
        self.cos = angles.cos().to(dtype)
        self.sin = angles.sin().to(dtype)

    def norm(self, x, weight):
        return F.rms_norm(x, (x.shape[-1],), weight, self.eps)

    @torch.inference_mode()
    def logits(self, rows, slots, starts, *, decode=False, observe=None):
        """One contiguous nonempty token span per slot. Return its final-position logits."""
        width = max(map(len, rows))
        lens = torch.tensor([len(row) for row in rows], device=self.device)
        ids = torch.tensor([row + [0] * (width-len(row)) for row in rows], device=self.device)
        slots_t = torch.tensor(slots, device=self.device)
        contiguous = slots == list(range(slots[0], slots[0] + len(slots)))
        cache_selection = slice(slots[0], slots[0] + len(slots)) if contiguous else slots_t
        offsets = torch.arange(width, device=self.device)
        valid = offsets[None, :] < lens[:, None]
        positions = torch.tensor(starts, device=self.device)[:, None] + offsets
        positions = torch.where(valid, positions, 0)
        batch_idx, token_idx = valid.nonzero(as_tuple=True)
        cache_rows = slots_t[batch_idx]
        cache_pos = positions[batch_idx, token_idx]
        end = max(start + len(row) for start, row in zip(starts, rows))
        mask = torch.arange(end, device=self.device)[None, None, None, :] <= positions[:, None, :, None]
        cos, sin = self.cos[positions][:, :, None, :], self.sin[positions][:, :, None, :]
        def rotate(x):
            a, b = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-b, a), dim=-1) * sin

        h = self.embedding[ids]
        for layer, (ln, qkv, bias, out, post, up, down) in enumerate(self.blocks):
            packed = F.linear(self.norm(h, ln), qkv, bias)
            q, k, v = packed.view(*ids.shape, -1, self.dim).split(
                [self.heads, self.kv_heads, self.kv_heads], dim=2)
            self.k[layer, cache_rows, cache_pos] = rotate(k)[batch_idx, token_idx]
            self.v[layer, cache_rows, cache_pos] = v[batch_idx, token_idx]
            keys = self.k[layer, cache_selection, :end].transpose(1, 2)
            values = self.v[layer, cache_selection, :end].transpose(1, 2)
            att = F.scaled_dot_product_attention(rotate(q).transpose(1, 2), keys, values,
                                                 attn_mask=mask, enable_gqa=self.heads != self.kv_heads)
            h = h + F.linear(att.transpose(1, 2).reshape(*ids.shape, -1), out)
            x = self.norm(h, post)
            if decode and self.sparse and len(rows) == 1 and width == 1:
                h = h + self.sparse[layer](x, up, down)
            else:
                gate, value = F.linear(x.to(up.device), up).chunk(2, dim=-1)
                activated = F.silu(gate) * value
                if observe is not None:
                    observe[layer].observe(x, activated)
                h = h + F.linear(activated, down).to(h.device)
        last = h[torch.arange(len(rows), device=self.device), lens - 1]
        return F.linear(self.norm(last, self.final_norm), self.output)

    def step(self, rows, slots, starts):
        return self.logits(rows, slots, starts).argmax(-1).tolist()

    def decode_step(self, rows, slots, starts):
        return self.logits(rows, slots, starts, decode=True).argmax(-1).tolist()


# Preserve the original import used by existing callers.
Qwen2 = RotaryDecoder
