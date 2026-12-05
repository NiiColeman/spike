"""Model construction for both the terminal and the routed service."""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from .architecture import native_supported
from .checkpoint import MANIFEST
from .model import RotaryDecoder


class TransformersDecoder:
    """Compatibility path for decoder-only text LMs with a standard Transformers KV cache."""
    def __init__(self, path, device, dtype, slots):
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, torch_dtype=dtype,
        ).to(device).eval()
        declared = getattr(self.model.config, "architectures", None)
        if declared and type(self.model).__name__ not in declared:
            raise ValueError(f"Expected causal LM weights for {type(self.model).__name__}, found {declared}")
        self.device = device
        self.cache = [None] * slots
        self.length = [0] * slots

    def release(self, slot):
        self.cache[slot] = None
        self.length[slot] = 0

    @torch.inference_mode()
    def logits(self, rows, slots, starts):
        logits = []
        for tokens, slot, start in zip(rows, slots, starts, strict=True):
            if start == 0:
                self.release(slot)
            if start != self.length[slot]:
                raise ValueError("Noncontiguous prefix in Transformers cache")
            ids = torch.tensor([tokens], device=self.device)
            end = start + len(tokens)
            result = self.model(input_ids=ids, attention_mask=ids.new_ones((1, end)),
                                past_key_values=self.cache[slot], use_cache=True, return_dict=True)
            if getattr(result, "past_key_values", None) is None:
                raise ValueError("Model must return a Transformers past_key_values cache")
            self.cache[slot], self.length[slot] = result.past_key_values, end
            logits.append(result.logits[0, -1])
        return torch.stack(logits)

    def step(self, rows, slots, starts):
        return self.logits(rows, slots, starts).argmax(-1).tolist()


def context_limit(config):
    for name in ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length"):
        if isinstance(config.get(name), int) and config[name] > 0:
            return config[name]
    return None


def load_decoder(path, device, dtype, slots, context, *, backend="auto", sparse_decode=False,
                 cold_ffn_on_cpu=False):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    maximum = context_limit(config)
    if maximum and context > maximum:
        raise ValueError(f"Requested context exceeds the model limit of {maximum}")
    if backend not in ("auto", "native", "transformers"):
        raise ValueError("backend must be auto, native or transformers")
    packed = (path / MANIFEST).is_file()
    if backend == "native" or (backend == "auto" and (packed or native_supported(config))):
        return RotaryDecoder(path, device, dtype, slots, context, sparse_decode=sparse_decode,
                             cold_ffn_on_cpu=cold_ffn_on_cpu)
    if packed or sparse_decode or cold_ffn_on_cpu:
        raise ValueError("Prepared checkpoints and sparse FFN options require the native backend")
    if config.get("is_encoder_decoder") or "vision_config" in config or "audio_config" in config:
        raise ValueError("Expected a decoder-only text language model")
    if config.get("quantization_config"):
        raise ValueError("Use an unquantized local checkpoint")
    return TransformersDecoder(path, device, dtype, slots)
