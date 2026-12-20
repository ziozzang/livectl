# Compatibility

livectl attaches to engine internals that are not a public API. This file records which engine versions were
tested, exactly which internals are touched, and what is expected to break when the engine changes. The same
information is enforced in code: `vllm/livectl_vllm/compat.py` and `sglang/livectl_sglang/compat.py` list every
symbol, and the plugin refuses to start when the running engine does not match (see "Start-up checks" below).

## Tested versions

All runs: Gemma 4 E4B (`google/gemma-4-E4B-it`, bf16), one NVIDIA A100 40 GB, eager mode.

| check | vLLM 0.35.0 | vLLM 0.34.0 | SGLang 1.0.1 | SGLang 1.0.0 |
|---|---|---|---|---|
| start-up version / symbol check | pass (19 symbols) | pass | pass (13 symbols) | pass |
| start-up self-test, eager mode | pass | pass | pass (prefill + decode) | pass (prefill + decode) |
| `lp_feat.py zero` — no-op loops bit-identical; loop requests never served from the prefix cache | 8/8 | 8/8 | 8/8 | 8/8 |
| `lp_feat.py kvsem` — token-by-token decode vs one-step prefill (mean per-layer relative error; plain model 0.9%) | 0.9–2.4% | 0.9–2.4% | 0.9–2.1% | 0.9–2.1% |
| `lp_feat.py adaptive` — fired == static loop, not fired == plain (bit-identical) | pass | pass | pass | pass |
| `lp_feat.py dyn` — per-token pass count follows the rules | 184/184 | 184/184 | 184/184 | 184/184 |
| `lp_feat.py batch` — non-looping rows of a mixed batch bit-identical | 4/4 | not run | 4/4 | not run |
| comparison with mlxcel (texts, next-token distribution, adaptive decisions, loop_optimize) | done | not run | done | not run |
| probe / steering / live-control regression (closed-loop rules, live control + SSE, hot attach, KV separation 14/14) | same as before the refactor | same | same | same |
| default (compiled / CUDA-graph) mode | start-up refused by the self-test; with `LIVECTL_SELFTEST=warn` loop requests get HTTP 500 | start-up refused | start-up refused; HTTP 500 with `warn` | start-up refused |
| what broke | — | — | — | two things, both fixed (below) |

What broke on SGLang 1.0.0, and how it is handled now:

1. **Control calls.** 1.0.0 has no `TokenizerManager.rpc_communicator` (added in 1.0.1), so every `/livectl/*`
   route failed with HTTP 500 while generation itself worked. The adapter now detects the transport at load time:
   the communicator on >= 1.0.1, the scheduler's ZMQ RPC address on 1.0.0, and it refuses to start when neither
   exists.
2. **Self-test coverage.** By default 1.0.0 runs prefill eagerly and only decode through a CUDA graph. A
   self-test on the first forward pass alone therefore passed in default mode. The self-test now runs on the first
   prefill pass *and* the first decode pass.

Supported range in code: vLLM `>=0.34.0,<0.36.0`, SGLang `>=1.0.0,<1.1.0`. Outside the range the plugin stops with
`IncompatibleEngine`; with `LIVECTL_ALLOW_UNTESTED=1` it starts if every symbol check passes (run the tests before
trusting it).

## Start-up checks

| check | when | on failure |
|---|---|---|
| engine version in tested range | plugin load, every process | vLLM: exception, engine does not start. SGLang: the process exits (SGLang would otherwise log the exception and run without the plugin) |
| every listed internal symbol exists with the expected parameters | plugin load | same |
| model layout: probe sites `layers.<n>.post_attention_layernorm` / `post_feedforward_layernorm`, decoder layers `layers.<n>` with `self_attn.attn`, layer `forward` parameters | model load (vLLM) / first forward (SGLang) | exception, engine does not start |
| input-batch fields (vLLM) | first pass with a livectl request | exception |
| self-test: sites and layers called once and in order; steering changes later sites; a test loop re-runs its layers | vLLM: after warm-up. SGLang: first prefill pass and first decode pass (launch warm-up request) | start-up fails (`LIVECTL_SELFTEST=warn` logs and continues, `off` skips) |
| per pass: all sites of the request's profile were called; decoder-layer hooks fired once each and in order | every forward pass with a livectl request | that request ends with HTTP 500 and no token |
| a request that asked for livectl options was really attached by the worker | every scheduler step | that request ends with HTTP 500 |

## What the adapters touch

### vLLM

Official extension points: `vllm.general_plugins` and `vllm.endpoint_plugins` entry points, `collective_rpc`,
`SamplingParams.extra_args` (`vllm_xargs`), request `cache_salt`, and PyTorch module hooks on the loaded model.
`--worker-extension-cls livectl_vllm.patches.WorkerExt` is supported as the official way to add the RPC method
(the plugin adds the same method itself when the flag is not given).

Wrapped methods (all in `vllm/livectl_vllm/patches.py`; the original is always called):

| symbol | used for |
|---|---|
| `vllm.v1.worker.gpu.model_runner.GPUModelRunner.load_model` | install hooks when the model exists |
| `GPUModelRunner.add_requests(scheduler_output)` | read `sampling_params.extra_args` of `scheduled_new_reqs` |
| `GPUModelRunner.prepare_inputs` | request ↔ token-row mapping from the returned input batch (`req_ids`, `query_start_loc_np`, `is_prefilling_np`, `num_computed_prefill_tokens_np`, `num_scheduled_tokens`, `prefill_len_np`, `num_tokens`, `num_tokens_after_padding`, `num_reqs`) |
| `GPUModelRunner.sample(hidden_states, input_batch, grammar_output)` and `GPUModelRunner.sampler(logits, ...)` | close the pass; scores and forced tokens on the logits |
| `GPUModelRunner._remove_request(req_id)` | drop request state |
| `GPUModelRunner._dummy_run(num_tokens, skip_eplb=)` | self-test forward pass |
| `vllm.v1.worker.gpu_worker.Worker.compile_or_warm_up_model` | run the self-test after warm-up |
| `vllm.v1.engine.core.EngineCore.preprocess_add_request(request)` | force `request.cache_salt`, drop `request.block_hashes` |
| `EngineCore.collective_rpc(method, timeout, args, kwargs)` | mirror profile digests |
| `vllm.v1.core.sched.scheduler.Scheduler.update_from_output`, `.finish_requests`, `.requests` | report failures / stops (`EngineCoreOutput`, `EngineCoreOutputs`, `FinishReason`, `RequestStatus`, `vllm.outputs.RequestError`) |

Model internals used by layer loops (`vllm/livectl_vllm/layers.py`):

| assumption | where it comes from |
|---|---|
| decoder layers are modules named `...layers.<n>`, called in order as `layer(positions, hidden_states, ...)` and returning `(hidden_states, ...)` | `vllm/model_executor/models/gemma4.py` (`_run_decoder_layers`, `Gemma4DecoderLayer.forward`) |
| a layer does not modify its input tensor in place | same |
| `layer.self_attn.attn` is the `Attention` module and the KV cache is read from `Attention.kv_cache` **at call time** | `vllm/model_executor/layers/attention/attention.py` (`get_attention_context`) |
| a KV-shared layer has `kv_sharing_target_layer_name = "...layers.<m>.self_attn.attn"` and its `kv_cache` is the target's tensor | `Gemma4Attention.__init__`, `bind_kv_cache` |
| a tensor shaped like the layer's KV cache can stand in for it (same block addressing) | Triton attention backend |

### SGLang

Official extension points: `sglang.srt.plugins` entry point, `HookRegistry` (every wrap below is a registered
hook), `sampling_params.custom_params`, request `extra_key`, `RpcReqInput`, and PyTorch module hooks.

| symbol | used for |
|---|---|
| `sglang.srt.managers.scheduler.Scheduler.handle_generate_request(recv_req)` (BEFORE) | read `custom_params`, force `extra_key` |
| `Scheduler.process_batch_result(batch, result)` (BEFORE / AFTER) | abort failed requests (`FINISH_ABORT`, `FINISH_MATCHED_STR`), clean up |
| `Scheduler.handle_rpc_request(recv_req)` (AROUND) | control calls (`RpcReqInput` / `RpcReqOutput`) |
| `sglang.srt.model_executor.model_runner.ModelRunner.forward(forward_batch)` (AROUND) | install, self-test, request ↔ row mapping (`rids`, `forward_mode`, `extend_seq_lens_cpu`, `extend_prefix_lens_cpu`) |
| `ModelRunner.sample(logits_output, forward_batch)` (AROUND) | scores and forced tokens on `next_token_logits` |
| `sglang.srt.entrypoints.http_server.app`, `get_global_state().tokenizer_manager` | HTTP routes |
| control transport, SGLang >= 1.0.1: `tokenizer_manager.rpc_communicator` (what `TokenizerManager.collective_rpc` uses) | send `RpcReqInput(method="livectl")` to every scheduler |
| control transport, SGLang 1.0.0: `TokenizerManager.init_ipc_channels(port_args)` (hooked to learn `port_args.rpc_ipc_name`), `io_struct.sock_send` / `sock_recv`, `utils.network.get_zmq_socket` | 1.0.0 has no RPC communicator in the tokenizer manager; the plugin binds the scheduler's ZMQ RPC address itself (the channel `Engine.collective_rpc` uses). One scheduler answers, so control calls are single-scheduler only on 1.0.0 |

Model internals used by layer loops (`sglang/livectl_sglang/layers.py`):

| assumption | where it comes from |
|---|---|
| decoder layers `...layers.<n>` are called in order with keywords `positions, hidden_states, per_layer_input, forward_batch` and return the hidden tensor | `sglang/srt/models/gemma4_causal.py` (`Gemma4TextModel.forward`) |
| the tensor between layers is the *written residual stream* of `forward_batch.residual_stream`; a tensor is handed to a layer with `residual_batch.set_written` and read with `residual_batch.snapshot` | `sglang/srt/layers/layer_boundary/residual/batch.py` |
| a layer's add+norm kernel updates its input tensor in place → inputs that must survive are cloned | `Gemma4DecoderLayer.forward` (`gemma_fused_add_rmsnorm`) |
| `layer.self_attn.attn.layer_id` names the KV buffers; a KV-shared layer carries the id of the layer it shares with | `Gemma4Attention.__init__` |
| the KV pool keeps per-layer `k_buffer[i]` / `v_buffer[i]` tensors in lists that the attention backend indexes at call time; the hybrid pool maps a layer id through `layers_mapping` to `full_kv_pool` / `swa_kv_pool` | `sglang/srt/mem_cache/memory_pool.py`, `swa_memory_pool.py`, `kv/router.py` |

## Fused kernels and layer order

A loop changes which layer follows which. Anything that pre-computes "the next layer's" work from the physical
layer index is wrong under a loop. (mlxcel had exactly this bug on CUDA: a fused kernel computed the input norm of
layer `i + 1` at the end of layer `i`; fixed in its v0.10.3 by taking the next *visited* layer.)

| engine path | cross-layer fusion? | effect on loops |
|---|---|---|
| vLLM Gemma 4, eager | none: each layer applies its own four norms; `residual` is not carried between layers | safe |
| vLLM compiled / CUDA-graph mode | the whole stack is one traced graph | hooks do not run → self-test fails, requests error |
| SGLang Gemma 4, eager, regular path | norm fusions exist (`gemma_qkv_rmsnorm`, `gemma_fused_add_rmsnorm`, `gemma_rmsnorm_residual_scalar`) but each uses the norms of the layer being executed; every layer writes the full residual stream at its exit | safe, with two consequences handled by the adapter: the stream object must be re-written through the accessor, and inputs are mutated in place |
| SGLang `SGLANG_GEMMA4_AR_FUSION=1` (`Gemma4TextModel._forward_ar_fusion`) | **yes** — the end of layer `idx` is fused with `layers[idx + 1].input_layernorm`, and decoder-layer modules are not called at all | not supported: layer hooks do not fire, so the self-test / per-pass check turns it into an error. (SGLang itself disables this path for models with per-layer embeddings such as E4B, and for TP = 1 quantisation layouts it does not match.) |
| SGLang models without per-layer embeddings | `post_feedforward_layernorm` is folded into `gemma_rmsnorm_residual_scalar`, so the `mlp` probe site module is never called | probes on `mlp` sites are reported as "hooks did not fire" (an error, not a silent miss) |
| SGLang CUDA-graph mode | graph replay | hooks do not run → self-test fails, requests error |

Note: SGLang 1.0.1 ships its own `--training-free-loop` (arXiv:2605.23872). It is a server-wide setting (not per
request), is not available for Gemma 4, uses a damped update rule, and keeps one KV entry per layer (iterations
overwrite it) — a different method from mlxcel's per-visit caches, so it is not used here.

## Where an engine upgrade is most likely to break this

1. **Renamed / re-signatured runner or scheduler methods** — caught at plugin load by the symbol check.
2. **Input-batch field names (vLLM), `ForwardBatch` field names (SGLang)** — caught on the first pass.
3. **Model implementation**: layer call signature, tuple vs tensor return, a new cross-layer fusion, layers no
   longer called one by one (e.g. a fused stack path becoming the default) — caught by the model-layout check, the
   self-test, or the per-pass "hooks fired in order" check.
4. **KV cache lookup no longer at call time** (e.g. buffers captured into a kernel argument table at start-up) —
   *not* detectable by a signature check. The self-test would still pass; `tests/lp_feat.py kvsem` and
   `tests/test_core_unit.py` are the tests that catch it. Run them on every new engine version.
5. **KV block copies / moves ordered by the engine** (vLLM `kv_cache_block_copies`, SGLang slot moves, host
   offload). Loop requests avoid the known cases by never sharing prefix-cache entries; a new mechanism that moves
   KV data of a live request would need the per-visit buffers to follow.
6. **SGLang residual-stream accessors** (`set_written`, `snapshot`) — caught by the symbol check; a semantic
   change would show up in `kvsem` / the mlxcel comparison.
7. **Sampler call shape** (logits row per request) — forced tokens and scores rely on it; the `zero` and `fail`
   tests cover it.
