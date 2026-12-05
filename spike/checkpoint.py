"""Prepare and read execution-order, pre-fused local checkpoints."""
import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


from .architecture import require_native


MANIFEST = "spike_checkpoint.json"
BLOCK = ("input_norm", "qkv", "qkv_bias", "out", "post_norm", "gate_up", "down")


def original_groups(path, layers, *, qkv_bias=True):
    """Read each shard once and fuse projections one layer at a time."""
    index = path / "model.safetensors.index.json"
    files = (sorted(set(json.loads(index.read_text())["weight_map"].values()))
             if index.exists() else ["model.safetensors"])
    with ExitStack() as stack:
        tensors = {}
        for file in files:
            handle = stack.enter_context(safe_open(path / file, framework="pt", device="cpu"))
            tensors.update(dict.fromkeys(handle.keys(), handle))
        def get(name):
            return tensors[name].get_tensor(name)
        shared = {"embedding": get("model.embed_tokens.weight"), "norm": get("model.norm.weight")}
        if "lm_head.weight" in tensors:
            shared["output"] = get("lm_head.weight")
        yield shared
        for layer in range(layers):
            prefix = f"model.layers.{layer}."
            def weight(name):
                return get(prefix + name + ".weight")
            qkv = [prefix + "self_attn." + p + "_proj." for p in ("q", "k", "v")]
            group = dict(zip(BLOCK, (
                weight("input_layernorm"), torch.cat([get(p + "weight") for p in qkv]),
                torch.cat([get(p + "bias") for p in qkv]) if qkv_bias else None, weight("self_attn.o_proj"),
                weight("post_attention_layernorm"),
                torch.cat([weight("mlp.gate_proj"), weight("mlp.up_proj")]), weight("mlp.down_proj"),
            ), strict=True))
            yield {k: v for k, v in group.items() if v is not None}


def group_file(index):
    return "shared.safetensors" if index == 0 else f"layer-{index-1:05d}.safetensors"


def packed_groups(path, layers, sparse, family="qwen2"):
    manifest = json.loads((path / MANIFEST).read_text())
    expected = f"spike-{family}-v1"
    if manifest.get("format") != expected or manifest.get("layers") != layers:
        raise ValueError("Incompatible prepared checkpoint")
    if sparse and not manifest.get("sparse"):
        raise ValueError("Sparse decode requires a checkpoint prepared with calibration")
    for i in range(layers + 1):
        file = path / group_file(i)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_WILLNEED"):
            with file.open("rb") as f:
                try:
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_WILLNEED)
                except OSError:
                    pass  # Some filesystems lack advisory readahead.
        with safe_open(file, framework="pt", device="cpu") as handle:
            yield {k: handle.get_tensor(k) for k in handle.keys()
                   if sparse or not k.startswith("sparse_")}


class WeightTransfer:
    """On CUDA, overlap filling pinned chunks from the mmap with DMA of the previous chunk."""
    def __init__(self, device, dtype, staged):
        self.device, self.dtype = torch.device(device), dtype
        self.staged = staged and self.device.type == "cuda"
        self.buffers = []
        self.pending = [None, None]
        self.turn = 0

    def copy(self, tensor, *, cpu=False):
        dtype = self.dtype if tensor.is_floating_point() else tensor.dtype
        if cpu or not self.staged or dtype != self.dtype:
            return tensor.to(device="cpu" if cpu else self.device, dtype=dtype)
        if not self.buffers:
            n = (8 << 20) // self.dtype.itemsize
            self.buffers = [torch.empty(n, dtype=self.dtype, pin_memory=True) for _ in range(2)]
        result = torch.empty(tensor.shape, device=self.device, dtype=dtype)
        src, dst = tensor.view(-1), result.view(-1)
        size = self.buffers[0].numel()
        for start in range(0, src.numel(), size):
            i = self.turn % 2
            if self.pending[i] is not None:
                self.pending[i].synchronize()
            count = min(size, src.numel() - start)
            buf = self.buffers[i][:count]
            buf.copy_(src[start:start + count])
            dst[start:start + count].copy_(buf, non_blocking=True)
            self.pending[i] = torch.cuda.current_stream(self.device).record_event()
            self.turn += 1
        return result

    def finish(self):
        for event in self.pending:
            if event is not None:
                event.synchronize()


def prepare(source, target, profiles=None, dtype=None):
    """Publish a complete directory only after all layers and tokenizer files are saved."""
    source, target = Path(source), Path(target)
    if target.exists():
        raise FileExistsError(target)
    config = json.loads((source / "config.json").read_text())
    require_native(config)
    layers = config["num_hidden_layers"]
    if (source / MANIFEST).exists():
        raise ValueError("Preparation requires an original safetensors checkpoint")
    if profiles is not None and len(profiles) != layers:
        raise ValueError("Expected one calibration profile per layer")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        assets = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                  "tokenizer.model", "chat_template.json", "chat_template.jinja", "merges.txt",
                  "vocab.json", "vocab.txt", "added_tokens.json", "special_tokens_map.json"}
        for file in source.iterdir():
            if file.is_file() and file.name in assets:
                shutil.copyfile(file, stage / file.name)
            elif file.name == "chat_templates" and file.is_dir():
                shutil.copytree(file, stage / file.name)
        for i, group in enumerate(original_groups(source, layers, qkv_bias=config["model_type"] == "qwen2")):
            if dtype is not None:
                group = {k: v.to(dtype) for k, v in group.items()}
            if i and profiles is not None:
                group.update(profiles[i-1].pack(group["gate_up"], group["down"]))
            save_file(group, stage / group_file(i))
        (stage / MANIFEST).write_text(json.dumps({
            "format": f"spike-{config['model_type']}-v1", "layers": layers, "sparse": profiles is not None,
        }) + "\n")
        stage.rename(target)
