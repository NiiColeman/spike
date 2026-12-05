# Spike inference

Spike is a single-host inference engine and specialist router for local decoder-only text models. Experts can use different architectures and tokenizers in the same service. Routing, preference learning, and the HTTP interface are shared across backends.

## Model support

| Checkpoint | Automatic backend | Available features |
| --- | --- | --- |
| Standard Qwen2/Qwen2.5 and Llama causal LMs with full attention, standard RoPE, and a supported SiLU MLP | Native PyTorch decoder | Batched forward passes, fixed KV slots, chunked prefill, prepared checkpoints, and optional calibrated sparse decode |
| Other compatible Hugging Face causal LMs, including GPT-2 and Llama variants with scaled RoPE | Transformers | Standard model forward with a separate KV cache per active request. The scheduler calls these models one sequence at a time. |
| Existing Spike Qwen2 prepared checkpoints | Native PyTorch decoder | The original checkpoint format and config files continue to work. |

Automatic selection reads the local checkpoint config. To pin an implementation, set `"backend": "native"` or `"backend": "transformers"` in that expert's config entry. The CLI accepts `--backend` before the subcommand when using `--checkpoint`. For example:

```sh
python -m spike --checkpoint /models/local-causal-lm --backend transformers chat 'Explain recursion.'
```

The compatibility backend requires an unquantized text checkpoint loadable by the installed `AutoModelForCausalLM` with standard `past_key_values` and local tokenizer assets. Some tokenizers need an additional package such as SentencePiece. A checkpoint with a chat template supports multi-turn messages. A base checkpoint without a template accepts a single user message as a plain-text prompt. Encoders, encoder-decoder models, multimodal inputs, and custom remote model code are outside the current interface.

## Run on CPU

Use Python 3.11 or later with PyTorch 2.5 or later. Installation from PyPI requires network access. The engine reads checkpoints locally.

```sh
python -m pip install -e .
python -m spike --checkpoint /path/to/Qwen2.5-0.5B-Instruct chat 'Explain recursion.' --max-tokens 64
```

For specialist routing, copy `models.example.json` to `models.json` and set each path to a local checkpoint directory; use an instruction-tuned model with a chat template for conversation. Relative model paths resolve from the config directory. The example uses a general model and a coding model. Its specialty scores are illustrative starting values.

```sh
python -m spike --config models.json chat 'Debug this Python function: def f(x): return x[0]' --user alice
python -m spike --config models.json chat 'Write a Python function to merge two sorted lists.' --user alice --compare
python -m spike --config models.json serve
```

The comparison command generates two answers, hides model names, and accepts an A/B vote. By default feedback is stored in `preferences.sqlite` in the current directory. Use the same `--db PATH` before the subcommand when running from different directories.

## HTTP interface

The server listens on loopback at port 8080 by default. This is a trusted-client interface. The supplied user identifier selects a preference profile. A multi-tenant deployment needs authenticated identities at its boundary.

```sh
curl -N http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","user":"alice","messages":[{"role":"user","content":"Write a Python iterator."}],"max_tokens":64,"stream":true}'

curl http://localhost:8080/v1/comparisons \
  -H 'Content-Type: application/json' \
  -d '{"user":"alice","messages":[{"role":"user","content":"Write a Python iterator."}],"max_tokens":64}'

curl http://localhost:8080/v1/feedback \
  -H 'Content-Type: application/json' \
  -d '{"user":"alice","comparison_id":"REPLACE_WITH_RETURNED_ID","winner":"b"}'
```

| Endpoint | Behavior |
| --- | --- |
| `POST /v1/chat/completions` | Greedy chat with text messages. Supports automatic routing or an explicit model ID, token limits, SSE streaming, and optional final stream usage. |
| `POST /v1/comparisons` | Returns a comparison ID and two answers in randomized order. Requires a user ID and two eligible experts. |
| `POST /v1/feedback` | Applies one vote for the requesting user. Repeating the same vote is idempotent. |
| `GET /v1/models` | Lists configured expert IDs. |
| `GET /metrics` | Reports queue depth, active slots, estimated remaining tokens, batch size high-water mark, processed tokens, forward passes, and health per replica. |

## Scheduling and routing

* **Expert selection.** A lexical classifier labels the latest user message as code, math, writing, or general. For each expert the router adds the configured specialty score and that user's learned offset for the task. Automatic routing tries models in score order until one can admit the request. An explicit model ID pins the request to that expert.
* **Preference updates.** Comparisons normally pair the highest-ranked expert with a random challenger. The difference in their scores predicts the vote probability. An explicit choice updates the two user/task offsets with a logistic-gradient step and mild shrinkage. SQLite commits the vote and both offsets in one transaction. The database stores identifiers, model pairs, score differences and choices. Prompt and answer text stay out of preference storage.
* **Replica placement.** Each entry in a model's `devices` list loads an independent copy. For example, `["cuda:0", "cuda:1"]` configures two replicas. Within one expert, the dispatcher prefers the replica with the least estimated remaining token work. The queue is bounded and saturation produces HTTP 503 when all eligible replicas are full. Each model must fit on one device.
* **Execution.** Each native replica reserves fixed KV-cache slots at startup. Finished and cancelled sequences release their slots. The scheduler admits queued requests between forward passes, schedules ongoing decodes first, then spends the remaining token budget on prompt chunks. Different-length rows share a padded batch with a causal mask and per-slot positions. KV storage scales with `2 × layers × slots × context × KV heads × head dimension × bytes per element`. Short requests still reserve a full slot.
* **Tuning.** Set `context`, `slots`, `token_budget`, `prefill_chunk`, and `queue_limit` per model. The context includes prompt and requested output. The budget counts valid tokens before padding and must be at least the number of slots. Select `float32`, `bfloat16` (default), or `float16` for compatible hardware. `cpu_threads` sets PyTorch intra-op parallelism.

The current scope is single-host data parallelism and greedy decoding. The native backend implements full causal attention and standard rotary embeddings. Distributed execution, tensor-parallel models, paged KV allocation and quantized checkpoints are outside this version. Router accuracy and throughput require workload-specific evaluation.

## Correctness tests

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v
```

The tests create tiny local checkpoints, compare decoder logits with Hugging Face Transformers, exercise batching and slot reuse, and drive the HTTP handlers in-process through generation, streaming, comparison, and feedback. They require no downloaded model.

## Prepared checkpoints and sparse decoding

**Cold starts.** Prepare a native-compatible Qwen2 or Llama checkpoint once, then use the output directory as the expert's `path` or pass it to `--checkpoint`. Use the same dtype for preparation and serving to avoid runtime conversion.

```sh
python -m spike --checkpoint /models/Qwen2.5-0.5B-Instruct prepare /models/qwen-prepared --dtype bfloat16
python -m spike --checkpoint /models/qwen-prepared chat 'Explain recursion.'
```

Preparation fuses the attention Q/K/V and feed-forward gate/up projections offline and saves indexed safetensors in execution order. It copies tokenizer assets and publishes the output directory after conversion completes. CPU replicas map tensors and request filesystem readahead where available. CUDA replicas use two reusable 8 MiB pinned buffers to overlap staging with device transfers. CPU page faults can move some loading cost into the first request. The server still initializes its configured replicas at startup. This local loader implements ideas from [ServerlessLLM](https://www.usenix.org/system/files/osdi24-fu.pdf).

**Sparse generation.** The native models’ SiLU activations are dense. Selecting a subset of feed-forward neurons approximates the model and may change its output. Sparse execution is opt-in. To prepare it, supply a local JSONL file containing one array of representative token IDs per line, encoded with the source model's tokenizer. Each sequence can contain up to 2,048 tokens or the model context limit, whichever is smaller.

```sh
python -m spike --checkpoint /models/Qwen2.5-0.5B-Instruct prepare /models/qwen-profiled \
  --dtype bfloat16 --calibration calibration.jsonl \
  --hot-fraction 0.25 --cold-fraction 0.125 --predictor-features 32
python -m spike --checkpoint /models/qwen-profiled --sparse-decode chat 'Explain recursion.'
```

Calibration runs a dense CPU pass, ranks neurons by accumulated absolute gated activation and selects input features by energy. On a single-sequence decode step, each layer computes the hot neurons and scores cold candidates using the selected input features. It computes the chosen cold neurons with their full weights. Prompt processing and batched decode use dense projections. At the example fractions, approximately 37.5% of neurons receive full evaluation on an eligible step. Actual speed and output quality require measurement on the target workload. Profiling adds hot weights and predictor tensors to the prepared checkpoint.

For a routed expert set `"sparse_decode": true` in its model entry. On CUDA, `"cold_ffn_on_cpu": true` keeps the full feed-forward weights and cold predictor on CPU and puts the compact hot weights on GPU. With that placement, dense prefill and multi-request feed-forward computation also run on CPU. The default keeps all weights on the configured device. The native implementation adapts the hot/cold idea to the native decoders’ SiLU layers. [PowerInfer paper](https://arxiv.org/abs/2312.12456)
