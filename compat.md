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
| the same regression after graph mode was added (0.3.0), eager mode: closed-loop outputs of 8 conditions x 24 prompts vs the earlier record | identical (tokens and log-probs 192/192) | not run | identical (192/192) | not run |
| default (compiled / CUDA-graph) mode | **graph mode** (see below) | eager controller only: start-up refused by the self-test | **graph mode** (see below) | eager controller only: start-up refused |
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

## Graph mode (the engines' default configuration)

Tested on vLLM 0.35.0 (torch.compile + `FULL_AND_PIECEWISE` CUDA graphs, AOT compile cache) and SGLang 1.0.1
(`breakable` prefill graphs, `full` decode graphs), Gemma 4 E4B, one A100. vLLM 0.34.0 and SGLang 1.0.0 were not
run in graph mode.

| check | vLLM 0.35.0 | SGLang 1.0.1 |
|---|---|---|
| start-up self-test through the recorded path | pass (decode-only batch and mixed batch) | pass (first prefill pass and first decode pass) |
| restart from the engine's compile cache | pass: artifact loaded, self-test passes, outputs bit-identical to the start that compiled | not applicable (graphs are captured at every start) |
| `tests/test_graph_unit.py` (no engine: Python hooks vs recorded operations, CUDA-graph replay, torch.compile) | 11 tests pass | 11 tests pass |
| block decisions vs mlxcel (3 monitors x 8 thresholds x 24 prompts) | 576/576 agree (252 blocked on both sides) | 576/576 (252) |
| per-token probe values vs the eager controller (same token history) | r = 0.99998, max difference 0.008; decisions at threshold 0.6: 2112/2112 | r = 0.999998, max 0.002; 2535/2535 |
| closed-loop rules: first changed step = first injected step; untriggered requests identical to the plain run | 97/97; 47/47 | 97/97; 47/47 |
| live control acts exactly at the acknowledged step (6 cases), stop | 6/6, stops | 6/6, stops |
| register / replace / remove on a running server (7 steps; a running request keeps its profile) | pass | pass |
| per-profile cache namespace with the prefix cache on (14 steps) | 14/14 | 14/14 |
| mixed batch: rows without a profile identical to an all-plain batch | 12/12 (offline engine) | 12/12 |
| refusals (loops, unrecorded decision site, level too low, full bank, row overflow) are explicit errors | all | all |
| requests without a profile vs a server without the plugin (24 prompts, top-20 log-probs of every step) | level `probe`: bit-identical; `steer` / `full`: not bit-identical (first-token log-prob difference: mean 0.08, max 0.44; same 40-token text for 17/24) | bit-identical at every level |

### Layer loops in graph mode (vLLM 0.35.0)

Gemma 4 E4B, one A100 80 GB, temperature 0, top-20 log-probs of every step. "eager server" = the same plugin
with `--enforce-eager` (the eager controller); "plugin-free" = the same vLLM without the plugin.

| check | result |
|---|---|
| looping requests vs the eager server: 10 loop specs (plain, `mhc_beta` birkhoff / anchor, sharpening, KV-source layers, KV-shared layers, a block across the first KV-shared layer, two blocks) x 8 prompts x 32 tokens | tokens and log-probs bit-identical 80/80 (2,560/2,560 steps), at levels `off`, `probe`, `steer` |
| the same with the sub-batch decode step replayed from its CUDA graph | bit-identical to the eagerly computed sub-batch and to the eager server |
| `adaptive_loops` (always / never / median threshold) and `dynamic_loops` with `timing: next` (threshold rule, two rules choosing 2 or 3 passes, live control) vs the eager server | bit-identical for every triggered loop and every per-token case (prefill scores identical; pass count follows the previous token's score 184/184 on both); untriggered adaptive requests: same text 8/8, not bit-identical (they return to the recorded pass) |
| a profile with a loop, a vector and a monitor at level `steer` vs the eager server | bit-identical 8/8 |
| requests without livectl options vs plugin-free, one at a time, 24 prompts x 64 tokens | bit-identical 1,536/1,536 steps (levels `off`, `probe`) |
| fixed batch (offline engine) of 8 looping (6 schedules) + 8 plain requests: plain rows vs plugin-free | bit-identical 8/8, twice |
| KV capacity reported by vLLM | 918,934 tokens at level `off` = plugin-free (917,790 at `probe`, 914,928 at `steer`: the recorded operations' memory) |
| prompt longer than one prefill step (2,802 tokens, chunked) with a loop: token-by-token decode vs one-shot prefill | top-1 agrees at every checked step; log-prob difference within the plain model's |
| loop pool full (`LIVECTL_LOOP_POOL_TOKENS=2048`, 16 concurrent long requests) | 8 served, 8 fail with an error naming the variable; plain requests served meanwhile |
| loop rule with `timing: same`, a schedule above the visit cap, an unknown loop key | HTTP 400 each |
| `tests/test_subbatch_unit.py` (no engine) | passes |

What graph mode relies on, beyond the eager-mode list below:

| assumption | where it comes from | if it breaks |
|---|---|---|
| forward hooks registered on the site modules before the engine records are part of the recording (vLLM: traced by torch.compile; SGLang: executed during CUDA-graph capture) | PyTorch | self-test fails at start-up (counter does not advance) |
| buffers registered on the site modules are graph *inputs* whose contents are read at replay time, and in-place writes to them (`copy_`, `add_` on whole tensors) are kept | torch.compile / AOTAutograd input-mutation handling; CUDA graphs replay on the captured addresses | self-test fails (stash not written) or the per-pass counter check fails the request |
| the site output is a 2-D `[token rows, hidden]` tensor whose first rows are the engine's real token rows in request order; padding rows follow | vLLM `GPUModelRunner.prepare_inputs` (`query_start_loc_np`), SGLang `ForwardBatch` (`extend_seq_lens`, decode: one row per request) | probe values of a request would come from another row: caught by the comparison tests, not by a start-up check |
| vLLM: `GPUModelRunner.load_model` returns before the first compiled call; `_dummy_run(num_tokens, uniform_decode=)` exercises the FULL graph (uniform one-token batch) and the PIECEWISE path (more tokens than request slots) | `vllm/v1/worker/gpu/model_runner.py` | hooks too late → self-test fails; self-test would exercise one path only |
| vLLM: `vllm.compilation.caching.aot_compile_hash_factors(vllm_config)` feeds the AOT compile-cache key (wrapped to append a marker of what is recorded) | `vllm/compilation/decorators.py` | symbol check at load; without the marker an artifact compiled *without* the operations could be loaded — then the self-test fails |
| SGLang: `ModelRunner.init_cuda_graphs` runs after the model is loaded and before any graph is captured (hooked `BEFORE`) | `sglang/srt/model_executor/model_runner.py` | hooks too late → self-test fails |
| at most `max_tokens` token rows per pass (vLLM `max_num_batched_tokens`; SGLang `max(max_prefill_tokens, chunked_prefill_size, max_running_requests) + 4096`) | engine configuration | a larger pass is left unsteered by the recording and its profile requests fail with an error |

Known engine-specific effects:

* **vLLM compiles the plugin's operations together with the model.** The first start after installing the plugin
  (or after changing `LIVECTL_GRAPH_*`) compiles from scratch; a start from the compile cache is as fast as
  without the plugin.
* **Numerics.** On SGLang a pass in the neutral state is bit-identical to the engine without the plugin. On vLLM
  this holds at level `probe` only. From level `steer` on, the compiler fuses the (zero) steering sum into the
  model's kernels; that changes where intermediate values are rounded to the model's 16-bit type, so outputs of
  requests *without* a profile differ at rounding level from a server without the plugin. Measured on the first
  generated token: log-prob difference mean 0.08 (max 0.44), KL 0.0008 — for comparison, vLLM's own eager and
  compiled modes differ by 0.09 (max 0.61), KL 0.0016, and two starts of the same configuration are
  bit-identical. Within one server the outputs are reproducible and do not depend on other requests' profiles.

### Layer loops in graph mode (SGLang 1.0.1)

Gemma 4 E4B, Triton attention, page size 1, one A100 80 GB, temperature 0, top-20 log-probs of every step.
"eager server" = the same plugin with both CUDA-graph backends disabled; "plugin-free" = SGLang without the plugin.

| check | result |
|---|---|
| looping requests vs the eager server, the same 10 loop specs x 8 prompts x 32 tokens | bit-identical 80/80 (2,560/2,560 steps): sub-batch run eagerly (levels `off`, `probe`) and with recorded decode steps (levels `off`, `steer`: 2,460 replays, 10 recordings, 0 steps that did not fit) |
| requests without livectl options vs plugin-free, one at a time, 24 prompts x 64 tokens | bit-identical 1,536/1,536 steps (levels `off`, `probe`, `steer`) |
| fixed batch (`/generate` with a list) of 8 looping (6 schedules) + 8 plain requests: plain rows vs an all-plain batch on plugin-free | bit-identical 8/8, twice (with and without recorded sub-batch steps) |
| KV capacity reported by SGLang (`max_total_num_tokens`, `--mem-fraction-static 0.8`) | 593,747 tokens plugin-free = level `off` = `probe` = `steer` |
| time per token (streamed, 64 tokens, median of 4 prompts) | plain 8.884 ms (plugin-free 8.882); looping 20.8 / 21.6 / 21.2 ms for 12–16 x2 / 20–28 x2 / 24–30 x2 (eager server: 95.4 / 103.2 / 97.5; sub-batch not recorded: 106.0 / 114.6 / 109.2); a plain request in a step with 1 / 4 looping requests: 20.9 / 21.9 ms |
| extra-pass KV held | only while a looping request runs: peak 108 tokens of slots in the 10-spec test; 0 after the requests ended |

SGLang internals the graph-mode loops use (`sglang/livectl_sglang/subrun.py`), all checked at start-up where they
are importable symbols:

| assumption | where it comes from | if it breaks |
|---|---|---|
| `ForwardBatch` is a dataclass whose per-token (`input_ids`, `positions`) and per-request fields (`req_pool_indices`, `seq_lens`, `extend_*`, `rids`, `lora_ids`, ...) can be cut to a subset of requests; other set fields make the sub-batch refuse (multimodal input, speculative decoding, DP attention / two-batch overlap) | `sglang/srt/model_executor/forward_batch_info.py` | the sub-batch fails its requests with a message naming the field |
| `RunnerIds.own_plan(forward_batch)` + `IterationIds.bind` turn a batch's allocator ids into the write ids of every sub-pool | `sglang/srt/mem_cache/kv/alloc/` | symbol check |
| `attn_backend.init_forward_metadata(forward_batch)` builds the read rails (full and window sub-pools) from `req_to_token` rows and lengths into `forward_metadata`, which the layers read at call time; the backend writes at `forward_batch.out_cache_loc` | `sglang/srt/layers/attention/triton_backend.py` | wrong results: caught by the bit-identity tests against the eager server, not at start-up |
| `ReqToTokenPool.alloc_rows` / `free_rows` / `write` and the token allocator's `alloc` / `free` hand out rows and slots that the scheduler does not track elsewhere | `sglang/srt/mem_cache/memory_pool.py`, `allocator/` | symbol check; a leak would show in SGLang's own idle memory check |
| the decode step's next-token logits are `logits_output.next_token_logits` [requests, vocab], written before `ModelRunner.sample` | `ModelRunner.forward` / `sample` | the sub-batch checks the shape and fails its requests |

### Layer loops in graph mode on Gemma 4 12B (vLLM 0.35.0, SGLang 1.0.1)

`google/gemma-4-12B-it` (bf16, 48 layers, no KV-shared layers and no per-layer inputs), one A100 40 GB, the same
10 loop specs as for E4B (they all fit in 48 layers), temperature 0, top-20 log-probs of every step. Pool for
the extra visits `LIVECTL_LOOP_POOL_TOKENS=8192` (vLLM). The eager-mode reference servers had to register one
loop profile at a time: their per-visit caches are full copies of each layer's KV (12.45 GiB for the 10 specs
at once, above the 12 GiB budget).

| check | vLLM 0.35.0 | SGLang 1.0.1 |
|---|---|---|
| looping requests vs the eager server (10 specs x 8 prompts x 32 tokens) | bit-identical 80/80 (2,560/2,560 steps), levels `off` and `probe`; sub-batch decode steps replayed from CUDA graphs (11 recordings, 4,067 replays, 0 failures) | bit-identical 80/80 (2,560/2,560 steps), levels `off` and `probe` |
| `adaptive_loops`, `dynamic_loops` (`timing: next`), live control vs the eager server | bit-identical for every triggered loop and per-token case; pass count follows the previous token's score 184/184 on both; untriggered adaptive requests: same text 8/8 | bit-identical for every triggered loop and per-token case; pass count follows the previous token's score 184/184 on both; untriggered adaptive requests: same text 7/8 |
| requests without livectl options vs plugin-free, 24 prompts x 64 tokens | bit-identical 1,536/1,536 steps (levels `off`, `probe`) | bit-identical 1,536/1,536 steps at level `off` (with `fa08b7e`; 0/24 before it); level `probe`: 0/24 (its recorded pass runs the unfused norm, see below) |
| fixed batch of 8 looping (6 schedules) + 8 plain requests: plain rows vs plugin-free | bit-identical 8/8, twice (offline engine) | bit-identical 8/8, twice (`/generate` with a list) |
| KV capacity reported by the engine (same memory fraction) | 22,918 tokens plugin-free = level `off` (two starts each, warm compile cache); 22,630 at `probe` | 30,165 tokens (`max_total_num_tokens`, `--mem-fraction-static 0.8`) plugin-free = level `off` |
| time per token, plain request alone | 20.685 ms (plugin-free 20.685 ms) | 20.161 ms (plugin-free 20.159 / 20.167 ms) |
| time per token, looping request alone (12–16 x2 / 20–28 x2 / 24–30 x2) | 44.0–45.1 / 45.6–46.7 / 44.8–45.9 ms (3 starts); eager server 79.7 / 85.4 / 82.6 ms | 44.9 / 46.4 / 45.7 ms; eager server 92.6 / 97.7 / 94.7 ms |

What is different from E4B:

* **Every layer owns its KV.** E4B's layers 24–41 read the KV of layers 22/23, so a loop inside 24–41 needs no
  extra KV and a loop across layer 24 has to give the shared layers the matching copy of the source layer's KV
  (livectl does; mlxcel's prompt tail trimming does not, issue #3862). On 12B there is no such boundary: every
  extra visit of every looped layer gets its own pool KV, local (sliding-window) layers 8 KiB per token per visit,
  global layers (5, 11, ..., 47; one KV head of 512, K = V) less. Any block can be looped.
* **vLLM 0.35 sizes its KV cache after warm-up.** A server that compiles from scratch keeps about 1 GiB more for
  transient activations than one that loads the compile cache (19,795 against 22,918 tokens here, with or without
  the plugin). Compare KV capacity between starts from the same cache state.
* **SGLang fuses the post-FFN norm on layers without per-layer inputs.** livectl routes those layers through
  SGLang's unfused path so that its hooks run. Up to `fa08b7e` this applied to every pass, so at level `off`
  requests without a profile were not bit-identical to the plugin-free server (0/24, about 1% slower). Now the
  engine's own passes keep the fused kernel at level `off`, and only livectl's sub-batch (and eager mode, and the
  recording levels `probe` / `steer`, where the hook must run in the recorded pass) use the unfused path.

## Several GPUs (code review; not run)

Only one GPU was available (Colab A100), so nothing below was measured on several GPUs.

**Tensor parallelism (TP).** Both engines load the plugin in every rank (vLLM: every worker; SGLang: every
scheduler process), and control calls reach every rank (vLLM `collective_rpc`, SGLang `rpc_communicator`; the
HTTP answer reports per-rank digests so an inconsistent registration is visible). What livectl reads and changes
is the residual stream after `post_attention_layernorm` / `post_feedforward_layernorm`, i.e. after the
all-reduce of the row-parallel `o_proj` / `down_proj`; it is the same tensor on every rank, so every rank computes
the same probe values, makes the same rule / block / adaptive decisions and adds the same steering vector. Each
rank keeps the KV of its own heads; the extra passes of a loop are per rank as well (vLLM: livectl's pool per
worker; SGLang: each rank's own allocator — slot numbers need not agree across ranks). The sub-batch forward
contains the layers' all-reduces, so all ranks must run the same sub-batches in the same order. That holds as long
as the decisions are the same on every rank (same request table, same replicated values); an error that happens
on one rank only (e.g. an out-of-memory error) would leave the other ranks waiting in a collective. With more than
one rank the sub-batch is not recorded into a CUDA graph on either engine (the engines' custom all-reduce needs
their graph-capture context; untested; `LIVECTL_SUB_GRAPH_TP=1` overrides).
`tests/test_tp_sim.py` simulates TP = 2 with two threads (sharded heads and MLP columns, own KV caches, own
controllers, a barrier as all-reduce): the ranks stay bit-identical and in lock-step, and the result equals the
unsharded model to 1e-14.

**Pipeline parallelism.** A loop block may span pipeline stages and the sub-batch runs the whole layer stack in
one process, so graph-mode loops are refused with an explicit message when `pipeline_parallel_size` / `pp_size`
is above 1. Probes and steering at the sites of a stage would work per stage (not tested).

**Data parallelism / DP attention.** Replicas are independent servers as far as livectl is concerned (each holds
its own requests); SGLang's DP attention changes the batch layout and is refused by the sub-batch (not tested).

**Hardware for a real test:** one machine with 2 GPUs of the same kind connected by NVLink (e.g. 2 x A100 80 GB
SXM or 2 x H100), for TP = 2 of Gemma 4 E4B on vLLM 0.35.0 and SGLang 1.0.1; 4 GPUs to also cover TP = 4 or a
larger model (Gemma 4 12B, Qwen4-35B-A3B).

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
| `GPUModelRunner._dummy_run(num_tokens, skip_eplb=, uniform_decode=)`, `.max_num_tokens`, `.max_num_reqs` | self-test forward passes; buffer sizes in graph mode |
| `vllm.compilation.caching.aot_compile_hash_factors(vllm_config)` | graph mode: marker in the compile-cache key |
| `vllm.v1.worker.gpu_worker.Worker.compile_or_warm_up_model` | run the self-test after warm-up |
| `vllm.v1.engine.core.EngineCore.preprocess_add_request(request)` | force `request.cache_salt`, drop `request.block_hashes` |
| `EngineCore.collective_rpc(method, timeout, args, kwargs)` | mirror profile digests |
| `vllm.v1.core.sched.scheduler.Scheduler.update_from_output`, `.finish_requests`, `.requests` | report failures / stops (`EngineCoreOutput`, `EngineCoreOutputs`, `FinishReason`, `RequestStatus`, `vllm.outputs.RequestError`) |

Additionally used by graph-mode layer loops (`vllm/livectl_vllm/subrun.py`, checked at load):

| symbol | used for |
|---|---|
| `GPUModelRunner.prepare_attn(input_batch)` (wrapped) | keep the step's block tables and slot mappings for the sub-batch |
| `vllm.v1.worker.gpu.attn_utils.build_attn_metadata(...)` | attention metadata of the sub-batch rows |
| `vllm.forward_context.set_forward_context(..., skip_compiled=True)`, `get_forward_context()` | run the model's own forward uncompiled for the sub-batch; swap a layer's metadata / slot mapping for an extra visit |
| `AttentionGroup.kernel_block_size`, `KVCacheConfig.kv_cache_groups[*].block_size / layer_names` | pool block numbering per KV-cache group |
| `Attention.kv_cache` as a per-layer view `[blocks, heads, tokens per block, 2 x head size]` (checked) | shape of the pool tensors |
| attention metadata is a dataclass with `block_table` and `slot_mapping` (checked; vLLM's Triton backend, the one Gemma 4 uses) | the extra visits' metadata = the step's metadata with the pool's block table |
| input batch fields `seq_lens`, `seq_lens_cpu_upper_bound`, `num_computed_tokens_np`, `positions`, `input_ids`, `prompt_lens`, `idx_mapping_np`, `cu_num_logits_np` | sub-batch inputs |
| `model.embed_input_ids(ids)` and `model(input_ids=, positions=, intermediate_tensors=, inputs_embeds=)` | the sub-batch forward (text inputs) |
| `platform.get_default_ir_op_priority(config with compilation off)`, `IrOpPriorityConfig.set_priority()` | the sub-batch uses the operation kernels of an uncompiled model (this makes it bit-identical to the eager-mode server) |
| `vllm.model_executor.layers.attention` Triton kernels accept a metadata `max_seq_len` of `max_model_len` at CUDA-graph capture (as vLLM's own FULL graphs) | recorded sub-batch decode steps |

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
| `sglang.srt.model_executor.model_runner.ModelRunner.forward(forward_batch)` (AROUND) | install (eager mode), self-test, request ↔ row mapping (`rids`, `forward_mode`, `extend_seq_lens_cpu`, `extend_prefix_lens_cpu`) |
| `ModelRunner.init_cuda_graphs` (BEFORE), `server_args.cuda_graph_backend_decode` / `_prefill`, `.disable_cuda_graph`, `.max_prefill_tokens`, `.chunked_prefill_size`, `.max_running_requests` | graph mode: install before capture; choose the mode; size the buffers |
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
| vLLM compiled / CUDA-graph mode | the whole stack is one traced graph | loops run on the sub-batch, which calls the model's own uncompiled forward (`skip_compiled`), i.e. the eager path above; the recording itself is not touched |
| SGLang Gemma 4, eager, regular path | norm fusions exist (`gemma_qkv_rmsnorm`, `gemma_fused_add_rmsnorm`, `gemma_rmsnorm_residual_scalar`) but each uses the norms of the layer being executed; every layer writes the full residual stream at its exit | safe, with two consequences handled by the adapter: the stream object must be re-written through the accessor, and inputs are mutated in place |
| SGLang `SGLANG_GEMMA4_AR_FUSION=1` (`Gemma4TextModel._forward_ar_fusion`) | **yes** — the end of layer `idx` is fused with `layers[idx + 1].input_layernorm`, and decoder-layer modules are not called at all | not supported: layer hooks do not fire, so the self-test / per-pass check turns it into an error. (SGLang itself disables this path for models with per-layer embeddings such as E4B, and for TP = 1 quantisation layouts it does not match.) |
| SGLang models without per-layer embeddings | `post_feedforward_layernorm` is folded into `gemma_rmsnorm_residual_scalar`, so the `mlp` probe site module is never called | probes on `mlp` sites are reported as "hooks did not fire" (an error, not a silent miss) |
| SGLang CUDA-graph mode | graph replay | layer loops are refused (graph mode has no loops); with the eager controller forced, hooks do not run → self-test fails |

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
