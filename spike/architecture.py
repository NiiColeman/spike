"""Capabilities shared by backend selection and offline checkpoint preparation."""


def native_supported(config):
    family = config.get("model_type")
    causal_class = {"llama": "LlamaForCausalLM", "qwen2": "Qwen2ForCausalLM"}.get(family)
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    return (causal_class is not None
            and config.get("architectures") in (None, [], [causal_class])
            and config.get("hidden_act", "silu") == "silu"
            and not config.get("use_sliding_window")
            and all(kind == "full_attention" for kind in config.get("layer_types") or [])
            and "full_attention" not in rope
            and rope.get("rope_type", rope.get("type", "default")) == "default"
            and rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 1.0)) == 1.0
            and not config.get("quantization_config")
            and not config.get("mlp_bias")
            and not (family == "llama" and config.get("attention_bias")))


def require_native(config):
    if not native_supported(config):
        raise ValueError("This operation requires a native-compatible Qwen2 or Llama checkpoint "
                         "(standard RoPE, full attention and bias-free SiLU MLP).")
