# livectl

Live activation probing, closed-loop steering and layer looping for **vLLM** and **SGLang** — as a plugin, with
no engine patches.

While a model generates, livectl can

* **probe** — read, at every token, how strongly a concept direction is present at chosen points inside the model;
* **detect and act** — when a probe crosses a threshold, block the request, or add / remove a steering vector from
  that very token (or the next one) on;
* **loop** — re-run a block of layers several times for a request ("loop engineering": more depth at inference
  time, no weight change), always, decided once from the prompt, or decided token by token from a probe;
* **be driven live** — register, replace and remove profiles on a running server, change a running request,
  and stream the probe values while it generates.

The probe, conditional-steer and loop semantics follow the mlxcel white-box inference fork (direction files,
`monitors`, `layer_loops`, `adaptive_loops`, `scan/loop_optimize`), so results obtained there can be reproduced
on a serving engine.

Author: Jioh Jung <ziozzang@skku.edu>, Sungkyunkwan University. License: Apache-2.0 (see `LICENSE`).

> **Status: research tool.** Probing, steering, rules and live control work in the engines' *default* serving
> configuration (vLLM: torch.compile + CUDA graphs, SGLang: CUDA graphs) — see "Two modes" below. Layer loops
> work in both engines' default configuration too ("Layer loops in graph mode"). Whatever a server cannot do is
> refused with an
> error when the profile is registered or the request arrives — a profile is never silently ignored, and the
> plugin never switches the engine to eager execution on its own.

## Layout

| path | distribution | what |
|---|---|---|
| `core/` | `livectl-core` | engine-independent controllers (`core.py`: Python hooks; `graph.py`: operations recorded into the compiled / captured forward pass), profiles, probes, rules, loops, self-test, HTTP routes |
| `vllm/` | `livectl-vllm` | vLLM adapter (`vllm.general_plugins` + `vllm.endpoint_plugins` entry points) |
| `sglang/` | `livectl-sglang` | SGLang adapter (`sglang.srt.plugins` entry point, `HookRegistry`) |
| `tests/` | | unit tests (no engine needed) and feature tests against a running server |
| `tools/` | | `loop_optimize.py`: find the block and repeat count to loop, by measuring |
| `compat.md` | | tested engine versions, every engine internal the adapters touch, what breaks when |

## Install

Install into the Python environment that already contains the engine you run (the engine is deliberately not a
dependency):

```sh
pip install "livectl[vllm]"      # or:  pip install ./core ./vllm
pip install "livectl[sglang]"    # or:  pip install ./core ./sglang
```

Uninstalling the packages restores the stock engine; nothing in the engine's files is modified.

## Start a server

```sh
# default serving configuration (graph mode: probes, steering, rules, live control, layer loops)
VLLM_PLUGINS=livectl vllm serve google/gemma-4-E4B-it --dtype bfloat16          # vLLM 0.35.0
# loops only, nothing recorded into the engine's forward pass (requests without a loop run exactly as without
# the plugin, bit for bit, at the same speed)
VLLM_PLUGINS=livectl LIVECTL_GRAPH_LEVEL=off vllm serve google/gemma-4-E4B-it --dtype bfloat16
python -m sglang.launch_server --model-path google/gemma-4-E4B-it               # SGLang 1.0.1

# eager configuration (eager mode: everything above plus layer loops; several times slower)
VLLM_PLUGINS=livectl vllm serve google/gemma-4-E4B-it --dtype bfloat16 \
    --enforce-eager --optimization-level 0                                      # vLLM 0.34.0, 0.35.0
python -m sglang.launch_server --model-path google/gemma-4-E4B-it \
    --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled  # SGLang 1.0.0, 1.0.1
```

The plugin picks its mode from the engine's configuration (`LIVECTL_MODE=eager|graph` overrides; forcing `eager`
on a recording engine fails the self-test).

At start-up the plugin

1. **checks the engine**: the version must be in the tested range and every internal symbol the adapter touches
   must exist with the expected parameters (`compat.md` lists them). Otherwise it stops with an
   `IncompatibleEngine` error naming what is missing. `LIVECTL_ALLOW_UNTESTED=1` accepts an untested version
   *if* all symbols check out.
2. **runs a self-test** on a real forward pass. Eager mode: every probe site and decoder layer must be called
   once and in order; a small steering at one site must change the later sites; a small test loop must re-run its
   layers and change what follows. Graph mode: the pass goes through the recorded path (replayed CUDA graphs) and
   must advance the in-graph pass counter, write every site's output buffer, change the later sites when a small
   steering vector is loaded into the bank, and return to the plain values when it is removed. If not, start-up
   fails. `LIVECTL_SELFTEST=warn` starts anyway (profile requests then fail with HTTP 500), `off` skips the
   test. (vLLM: after warm-up, once on a decode-only batch and once on a mixed batch, which use different graphs.
   SGLang: on the first prefill pass and the first decode pass, i.e. during the launch warm-up request.)

`GET /livectl/status` shows the result of both.

## Two modes

| | eager mode (`core.py`) | graph mode (`graph.py`) |
|---|---|---|
| engine configuration | eager: no torch.compile, no CUDA graphs | the default: vLLM torch.compile + CUDA graphs, SGLang CUDA graphs (prefill and decode) |
| how it acts | Python forward hooks, run on every pass | tensor operations on fixed-size buffers, hooked onto the sites **before** the engine compiles / captures, so they are part of the recording; per pass only buffer *contents* change |
| probes: `flag`, `block` | yes | yes |
| conditional steering (monitor `action: steer`, decided at every site) | yes | yes at `LIVECTL_GRAPH_LEVEL=full` |
| vectors, `add` / `remove` rules (`timing: next`), `hold` | yes | yes at level `steer` (the default) or `full` |
| rules with `timing: same` (decide and act within the same token) | yes, at any site | yes, at the decision sites recorded at start-up (`LIVECTL_GRAPH_DECIDE`) |
| register / replace / remove profiles on a running server | yes | yes — bank rows are rewritten, nothing is recorded again |
| live control of a running request, SSE of probe values | yes | yes |
| per-profile cache namespace (prefix cache stays on) | yes | yes |
| captures (`lc_capture`), scoring (`lc_force`, `lc_score`, `lc_ref_*`) | yes | yes |
| layer loops (`layer_loops`, `adaptive_loops`, `dynamic_loops`, `lc_loops`, rules with `do: loop`) | yes | **vLLM: yes**, on a separate sub-batch (see "Layer loops in graph mode"); loop rules only with `timing: next`. SGLang: no |

Anything the running server cannot do is answered with an explicit error: HTTP 400 when the profile is
registered (e.g. a loop on SGLang in graph mode, a loop rule with `timing: same` in graph mode, conditional
steering below level `full`, a same-token rule that would have to decide at a site that was not recorded, a full
bank), HTTP 400 / 500 on the request (`lc_loops` on SGLang in graph mode; more profile-carrying requests in one
forward pass than `LIVECTL_GRAPH_ROWS`; the loop KV pool is full).

### What graph mode records

Fixed at server start (changing it means restarting, and on vLLM compiling again):

| variable | default | meaning |
|---|---|---|
| `LIVECTL_MODE` | `auto` | `auto`: graph mode when the engine compiles / captures, else eager mode. `eager`, `graph` force one. |
| `LIVECTL_GRAPH_LEVEL` | `steer` | `off`: nothing is recorded; every request with a profile is served by the sub-batch (vLLM). `probe`: sites only write their output (read-only profiles). `steer`: plus the steering sum and the same-token decision points. `full`: plus per-site probe values for conditional steering (monitor `action: steer`). Lower levels cost less (see "Cost"). |
| `LIVECTL_GRAPH_STEER_SITES` | all | sites that can be steered, e.g. `10-30`. Vectors (and same-token decision points) must lie inside. Fewer sites cost less. |
| `LIVECTL_GRAPH_COND_SITES` | the steer sites | at level `full`: sites with conditional steering |
| `LIVECTL_GRAPH_SYNC` | off | `1`: evaluate every pass right after it ran (see step 3 below) |
| `LIVECTL_GRAPH_ROWS` | 64 | requests carrying a profile that one forward pass can hold. Requests beyond it fail with an error naming this variable; requests without a profile are not counted. |
| `LIVECTL_GRAPH_VECTORS` | 8 | rows of the vector bank: distinct (direction file, site set) pairs among the registered profiles' vectors |
| `LIVECTL_GRAPH_COND` | 4 | rows of the conditional-steering bank: distinct (direction file, site set, `steer_scale`) |
| `LIVECTL_GRAPH_SAME` | 4 | same-token rule slots |
| `LIVECTL_GRAPH_DECIDE` | `every4` | sites where a same-token rule may decide: the attention site of every 4th layer, `none`, or a list such as `20.attn,24.attn`. A `timing: same` rule decides at the first site of its vector, which must be one of these. |

Bank rows are shared by profiles with the same content, counted by use (registered profiles and running
requests), and reused when free. Thresholds, scales, gains and coefficients are per request, not per bank row.

### How a pass works in graph mode

1. *Before the forward pass* the host writes: which token row is the last token of each request slot, which slot
   each token row belongs to, each slot's vector coefficients (profile defaults, rules that are on, live
   control), and — when used — thresholds and scales for conditional steering and same-token rules.
2. *Inside the recording*, at every site: copy the last-token rows to a stash; (level `full`) compute this site's
   probe values, compare with the slot's threshold; add `coefficients · bank` to the token rows of each slot.
   At a decision site: mean probe value over the sites seen so far → raise the slot's coefficient from this site
   on. A counter is incremented at the first and at the last site.
3. *After the forward pass* the host queues one read-back (each request's probe values are computed on the
   device from the stash with its own profile's directions, so the number of *monitors* is not limited by a
   bank) and puts the buffers back to the neutral state, in which the recorded operations add exact zeros. The
   numbers are then evaluated by the same decision code as eager mode (block, rules, hold, control, record) —
   *when* depends on who needs them, so that the host does not wait for the device more than necessary:
   right away if this step's sampling depends on them (a `block` monitor or rule, a stop, a capture, a request's
   first pass); at the start of the next pass if the profile has rules; otherwise whenever they have arrived
   (at the latest on the next control call or when the request ends).

Consequences:

* **Delay of the closed loop**: `timing: same` acts on the token being computed (0 tokens); `timing: next`, `hold`
  and live control act from the next token (1 token); `block` drops the token of the step that fired (or emits
  it and stops, `block_mode: mlxcel`). Same as eager mode.
* **Not silently ignored**: if the counter did not advance during a pass that carried a profile (the recording
  does not contain the operations — e.g. the engine reused a recording made without the plugin), the request
  fails with HTTP 500. On vLLM the plugin also adds a marker to the compile-cache key, so artifacts compiled with
  and without the recorded operations are never mixed up.
* **Passes livectl does not bracket** (warm-up, requests without a profile) run in the neutral state. On
  SGLang such a pass is bit-identical to the engine without the plugin at every level. On vLLM it is bit-identical
  at level `probe`; from level `steer` on the compiler fuses the (zero) steering sum into the model's kernels,
  which moves where intermediate values are rounded, so outputs differ at rounding level from a server without
  the plugin — about as much as vLLM's own eager and compiled modes differ from each other. They stay
  reproducible and independent of what other requests in the batch do.

### Cost

Gemma 4 E4B (bf16), one A100 40 GB, 64 generated tokens. "single": four requests one after another, ms per
token. "32": 32 concurrent requests, tokens per second. Percentages are relative to the same engine without the
plugin.

| server | request | vLLM 0.35.0 single / 32 | SGLang 1.0.1 single / 32 |
|---|---|---|---|
| no plugin | | 10.1 / 2603 | 10.6 / 2408 |
| level `probe` | no profile | 10.3 (+2%) / 2581 (−1%) | 10.9 (+3%) / 2352 (−2%) |
| | flag monitor (1 or 3) | 10.4–10.5 (+3–4%) / 2543–2563 (−2%) | 11.0–11.1 (+4–5%) / 2304–2307 (−4%) |
| | block monitor | 12.0 (+18%) / 2027 (−22%) | 13.6 (+28%) / 1890 (−22%) |
| level `steer`, `LIVECTL_GRAPH_DECIDE=none` | no profile | 10.7 (+6%) / 2566 (−1%) | 11.4 (+7%) / 2294 (−5%) |
| | vector | 10.8 (+7%) / 2465 (−5%) | 11.4 (+8%) / 2240 (−7%) |
| level `steer` (default) | no profile | 11.4 (+13%) / 2431 (−7%) | 12.1 (+14%) / 2182 (−9%) |
| | flag monitor | 11.6 (+15%) / 2357 (−9%) | 12.2 (+16%) / 2120 (−12%) |
| | vector | 11.5 (+14%) / 2328 (−11%) | 12.2 (+15%) / 2137 (−11%) |
| | add / remove rule (next or same token) | 11.6 (+15%) / 2319–2325 (−11%) | 13.3 (+26%) / 1938–1945 (−19%) |
| | block monitor | 13.1 (+30%) / 1869 (−28%) | 14.8 (+40%) / 1766 (−27%) |
| level `full`, steer sites `10-30` | conditional steering | 11.5 (+14%) / 2360 (−9%) | 12.8 (+21%) / 2042 (−15%) |
| level `full` | no profile | 12.3 (+22%) / 2219 (−15%) | 14.4 (+36%) / 1870 (−22%) |
| | conditional steering | 12.5 (+24%) / 2153 (−17%) | 14.6 (+38%) / 1812 (−25%) |
| eager mode, for comparison | vector | 76.9 / 396 | 91.7 / 335 |

Where the time goes:

* **The recorded operations** run for every request, with or without a profile — that is the "no profile" row.
  vLLM's compiler fuses them into the model's kernels; SGLang replays them as individual small kernels, so the
  same level costs more there, and most at level `full` (a dozen small kernels at each of the 84 sites).
  Recording fewer steer sites, no decision sites, or a lower level makes it cheaper.
* **A profile** adds about 0.1 ms per token for the host's bookkeeping, as long as the host need not wait for
  the device.
* **Waiting for the device** is what `block` (and stop, captures, a request's first pass) costs: the decision
  must reach this step's sampling, so the host waits for the forward pass instead of preparing the next one
  (+1.5 ms per token on vLLM, +2.6 ms on SGLang). Rules wait at the start of the next pass; that is free on vLLM
  and costs about 1.1 ms on SGLang, whose scheduler otherwise launches the next pass before the current one has
  finished.
* **Memory**: the buffers take about 0.1 GB. The captured graphs grow by about 0.2 GB at level `steer` and
  0.4–0.6 GB at level `full` (vLLM: 0.92 / 1.15 instead of 0.74 GiB, which leaves 3% / 6% fewer KV-cache tokens at
  the same `--gpu-memory-utilization`; SGLang's KV pool size did not change).
* **Start-up**: SGLang captures 1–8 s longer. vLLM compiles once per `LIVECTL_GRAPH_*` setting (48–105 s
  instead of about 40 s); later starts load the compile cache as usual. (On a start that compiles, vLLM 0.35
  reserves about 5 GiB for the compiler and sizes its KV cache smaller — with or without the plugin; restart
  once to get the full cache.)

## Use

Per-request options travel in the engine's official extension field — `vllm_xargs` on vLLM, `custom_params`
(inside `sampling_params` on `/generate`, top level on the OpenAI routes) on SGLang:

| option | meaning |
|---|---|
| `lc_profile` | name of a registered profile |
| `lc_id` | a tag; `GET /livectl/requests/<tag>` returns the per-step record |
| `lc_control` | `1` = allow live control of this request (it then gets a private cache namespace) |
| `lc_loops` | an inline `layer_loops` list for this request only, as JSON text (both engines only accept scalars and flat lists here); replaces the profile's static loops |
| `lc_force` | token ids to teacher-force; the record holds the log-prob of each under the unforced distribution |
| `lc_score` | `1` = record the entropy of every step's next-token distribution |
| `lc_ref_store` / `lc_ref_kl` | store this request's first next-token distribution under a name / record the KL of this request's against a stored one |
| `lc_capture` | sites (e.g. `"0-41.mlp"`) whose last-token activation is returned for the prefill step (`lc_capture_steps: 1` returns it for every step, up to 64 — a diagnostic) |

```sh
B=http://127.0.0.1:8000; H='Content-Type: application/json'
curl -X POST $B/livectl/profiles -H "$H" -d @profile.json          # register / replace, no restart
curl $B/v1/completions -H "$H" -d '{"model":"m","prompt":"...","max_tokens":64,
     "vllm_xargs":{"lc_profile":"deep_when_hard","lc_id":"req-1","lc_control":1}}'
curl $B/livectl/requests/req-1                                     # per-step probes, rules, loops
curl -N $B/livectl/requests/req-1/stream                           # the same, live (SSE)
curl -X POST $B/livectl/control -H "$H" -d '{"id":"req-1","set":{"loops":{"deep":2}}}'
curl -X DELETE $B/livectl/profiles/deep_when_hard
```

### Profile

```jsonc
{
  "name": "deep_when_hard",
  "adapters": {"hard": "/path/to/direction.safetensors"},      // mlxcel direction files (or {"b64": ...})

  // probes: z = 0 at the level of the contrast sentences, 1 at the level of the concept sentences
  "monitors": [{"name": "hard", "adapter": "hard", "sites": "8-15", "threshold": 0.6,
                "action": "flag"}],                             // flag | block | steer (+ "steer_scale")

  // named steering terms, one coefficient per request (0 = asleep)
  "vectors": [{"name": "calm", "adapter": "hard", "sites": "20-30", "scale": 0.0}],

  // layer loops ------------------------------------------------------------------------------------
  // (a) static: always on.  Same fields as mlxcel's LayerLoopSpec.
  "layer_loops": [{"start": 12, "end": 16, "repeats": 2, "mhc_beta": 0.25}],
  // (b) decided once per request from the prompt's probe score (mlxcel `adaptive_loops`): if the score is in
  //     [min_score, max_score] the whole request, prompt included, runs with these loops
  "adaptive_loops": [{"monitor": "hard", "min_score": 0.55,
                      "layer_loops": [{"start": 12, "end": 16, "repeats": 2, "mhc_beta": 0.25}]}],
  // (c) decided per token by rules: declare the block, let rules commit 2..max_repeats passes
  "dynamic_loops": [{"name": "deep", "start": 12, "end": 16, "max_repeats": 3, "mhc_beta": 0.25}],

  "rules": [
    {"monitor": "hard", "op": ">=", "value": 0.6, "do": "loop", "loop": "deep", "repeats": 2,
     "timing": "same", "hold": 0},                              // loop this very token
    {"monitor": "hard", "op": ">=", "value": 0.8, "do": "loop", "loop": "deep", "repeats": 3,
     "timing": "next", "hold": 4},                              // from the next token, keep 4 more tokens
    {"monitor": "hard", "op": ">=", "value": 0.9, "do": "remove", "vector": "calm", "scale": 0.2}
  ]
}
```

Loop fields: `start`/`end` (end exclusive) select the block, `repeats` the number of passes (2 = one extra pass;
at most 8). `mhc_beta` in (0, 1) mixes each extra pass with the first one instead of overwriting
(`mhc_mode`: `birkhoff` — default — or `anchor`); `sharpen_eps` / `sharpen_gain` sharpen the first pass's block
update. Overlapping blocks: the earlier one is kept. A schedule longer than 4× the model depth is rejected (mlxcel
truncates it silently).

Rule timing: `next` decides from the whole step and acts from the next token; `same` decides from the probe sites
seen so far and acts on the current token — for a loop rule that means sites up to the last layer of the block.
When several loop rules fire, the largest `repeats` wins.

## Layer loops in graph mode (vLLM and SGLang)

A recorded forward pass runs every layer once, in order, for every token row, so a loop cannot be part of it.
livectl therefore leaves the recording alone and computes looping requests separately:

1. vLLM runs its recorded forward pass for the whole batch, unchanged. A request without a loop is computed
   exactly as without the plugin: nothing is added to its computation or to its KV cache.
2. Before sampling, the requests that loop (the **sub-batch**) are computed again on their own token rows with
   the eager controller (the same code as eager mode, with vLLM's uncompiled operations), and their rows of the
   output are replaced. Requests with different loop schedules form separate sub-batches, so no request computes
   a layer visit it does not need. The sub-batch writes every layer's KV for its rows again, so the looping
   request's cache is consistent with its own computation.
3. The KV of the extra visits goes to a **separate paged pool** owned by livectl: only sub-batch requests get
   blocks in it, as many as their length needs (`LIVECTL_LOOP_POOL_TOKENS`, default 65536 tokens of capacity; a
   pool tensor per extra layer visit, allocated when a loop with that block is first used). vLLM's KV pool is
   not touched: the number of requests it can hold is the same as without the plugin.
4. A decode step of a sub-batch with a fixed loop (`layer_loops`, `lc_loops`, an `adaptive_loops` loop that
   triggered) and no per-site operation (monitor, vector, rule, capture) is recorded into a CUDA graph of its own
   on the second step with that schedule and replayed afterwards (`LIVECTL_SUB_GRAPH=0` turns it off,
   `LIVECTL_SUB_GRAPH_ROWS` caps the rows, default 8). Other cases run eagerly every step.
5. A request whose loop decision leaves it without a loop (an `adaptive_loops` rule that did not trigger)
   returns to the recorded pass after its prompt step (its later steps are not traced).

Results (Gemma 4 E4B, vLLM 0.35.0, A100): looping requests give the same tokens and log-probs as the eager-mode
server bit for bit (10 loop specs, `adaptive_loops`, `dynamic_loops` with `timing: next`, live control);
requests without a loop are bit-identical to a server without the plugin, alone and inside a batch that also
holds looping requests; time per token of a looping request 19.6–20.3 ms against 8.5 ms for a plain request
and about 78 ms on the eager-mode server. A step that contains a looping request takes that long for every
request in it (the batch waits for the sub-batch).

Gemma 4 12B (no KV-shared layers, A100 40 GB) gives the same picture on vLLM and SGLang: looping requests
bit-identical to the eager-mode server (80/80), plain requests bit-identical to the plugin-free server and the same
KV capacity, plain 20.7 / 20.2 ms per token, looping 44–47 ms against 80–98 ms on the eager-mode servers. Every
layer of 12B owns its KV, so each extra visit of each looped layer takes pool KV (no free visits as on E4B's
KV-shared layers); size `LIVECTL_LOOP_POOL_TOKENS` to the concurrent looping tokens on small cards (8192 was used
there). Details in `compat.md`.

Not supported in graph mode (refused): loop rules with `timing: same` (they would decide inside the recorded
pass). Multimodal inputs in a looping request were not tested.

### SGLang

Same design, with two differences that follow from SGLang's memory layout:

* **Where the extra visits' KV lives.** SGLang addresses its KV cache by token slots through a request table
  (`req_to_token`). livectl takes, for each looping request only, one request-table row per extra pass and as
  many token slots as the request is long from SGLang's own allocator, and returns them when the request ends.
  The keys/values of pass *p* of layer *L* are written into layer *L*'s own buffer at the pass-*p* slots. Nothing
  is reserved at start-up: the KV capacity SGLang reports (`max_total_num_tokens`) is the same as without the
  plugin, and requests without a loop never hold such slots. While a looping request runs, its extra passes use
  capacity of the shared pool as a longer request would. When the pool has no free slots, the looping request
  is stopped with an error (other requests are not affected).
* **How a visit reaches its slots.** SGLang's attention reads through the backend's per-step metadata
  (`attn_backend.forward_metadata`, from `init_forward_metadata`) and writes at `forward_batch.out_cache_loc`. The
  sub-batch is planned once per extra pass with that pass's request-table rows and slots; binding a visit to a
  layer swaps that metadata and the write locations in for the duration of the layer call (full and
  sliding-window sub-pools alike).

The sub-batch's next-token logits replace the looping requests' rows of the batch's logits before sampling (SGLang
computes the logits inside its recorded decode step). A decode step of a fixed-loop sub-batch is recorded into a
CUDA graph of its own on the second step with that schedule (the metadata is still planned eagerly every step
and copied into persistent buffers; the attention backend's host-side kernel choice is part of the graph key).
`LIVECTL_SUB_GRAPH=0`, `LIVECTL_SUB_GRAPH_ROWS` as for vLLM. A failure inside the sub-batch fails its requests
only.

Results (Gemma 4 E4B, SGLang 1.0.1, Triton attention, A100 80 GB): looping requests bit-identical to the
eager-mode server for the same 10 loop specs (80/80 requests, 2,560/2,560 steps; levels `off`, `probe` and `steer`, with
and without the recorded decode steps); requests without a loop bit-identical to a server without the plugin (24 prompts x 64
tokens, levels `off`, `probe` and `steer`; and inside a fixed batch with 8 looping requests, 8/8 twice); KV capacity
593,747 tokens with and without the plugin; time per token: plain 8.88 ms (8.88 ms without the plugin), looping
20.8–21.6 ms (eager-mode server 95–103 ms; 106–115 ms when the sub-batch is not recorded).

### LoRA adapters

With `--enable-lora` the sub-batch maps its own rows to adapters (vLLM: `_set_active_loras` for the sub-batch
rows, restored before the batch's logits; SGLang: `lora_manager.prepare_lora_batch` on the sub-batch), so a
request can use an adapter, a steering profile and a loop at once. Sub-batch steps with adapter rows run eagerly.
Tested on vLLM 0.35.0 only: SGLang 1.0.1 does not load a LoRA adapter for Gemma 4 E4B at all (its LoRA buffers
assume one `head_dim` for all layers; the server stops at start-up), so the SGLang path is untested.
Note that LoRA kernels of both engines are not bit-for-bit reproducible from run to run (vLLM 0.35.0 measured:
the same fixed batch twice gives different log-probs for some adapter rows; rows without an adapter are
identical), so comparisons involving adapter rows can only be made up to that noise.

## Virtual models

A virtual model is a model name that stands for a value-level composition — a served model or LoRA adapter, a
livectl profile, and sampling defaults — in the spirit of mlxcel's profile-named models. Nothing is loaded or
compiled: the name is resolved in the HTTP process when a request arrives.

```sh
curl -X POST $B/livectl/virtual_models -H "$H" -d '{"name": "writer-calm", "model": "my-lora",
     "profile": "calm_steer", "defaults": {"temperature": 0.7, "max_tokens": 256}}'
curl $B/v1/chat/completions -H "$H" -d '{"model": "writer-calm", "messages": [...]}'
curl $B/v1/models                                                   # lists writer-calm next to the served models
curl -X DELETE $B/livectl/virtual_models/writer-calm
```

`model` is what the engine itself would accept (vLLM: the served name or a `--lora-modules` name; SGLang: the
served name or `base:adapter`). The virtual model's profile replaces a profile the request names itself; the
defaults fill only fields the request leaves out. Registration fails if the profile is not registered. The table
lives in the HTTP process (one API server process; it is not persisted across restarts).

## How looping works here (eager mode)

* **Hooks, not patches.** The engine keeps running its own layer loop. livectl registers PyTorch forward hooks on
  the decoder-layer modules; when the engine finishes the last layer of a block, the hook re-invokes the block's
  layers with the arguments the engine used and returns the looped state as that layer's output.
* **Every visit has its own KV cache.** Pass *p* of a layer attends to what pass *p* wrote for the earlier
  tokens, exactly as in mlxcel. For each repeat pass of each layer in a block livectl allocates one more KV buffer
  of the engine's size and points the attention at it for the duration of that call. (Letting all passes share
  the engine's cache makes decoding inconsistent with prefill; `tests/` demonstrates that.)
  The memory is allocated when the profile is registered and is limited by `LIVECTL_LOOP_CACHE_GB` (default 12);
  beyond it the registration or request is refused with HTTP 400. Cost per extra layer visit, Gemma 4 E4B:
  vLLM 0.35 about 0.70 GiB (a layer's cache is a view of a quarter of the whole KV pool, whatever the pool size),
  SGLang about 39 MB at `--max-total-tokens 24000` (proportional to the token capacity).
* **Per request, inside a batch.** The engine computes a batch in one tensor, so a repeat pass runs for every
  row; its result is merged back with `torch.where` only into the rows of requests that loop. Other requests stay
  bit-identical. Layers that read another layer's KV cache (Gemma 4's shared-KV layers) are run once per group of
  rows that must read a different copy.
* **Per-token loops compute the branch always.** A request with `dynamic_loops` runs the repeat passes at every
  token so that their caches stay complete, and a rule only decides whether the looped result is *used* for this
  token. If no rule fires the output is bit-identical to the plain model; if a rule always fires it is
  bit-identical to the static loop. (So per-token loops buy control, not speed; `adaptive_loops` skips the extra
  compute for requests that do not trigger.)
* **Private cache namespace.** A request with any kind of loop never shares prefix-cache entries: its extra KV
  buffers are outside the engine's cache bookkeeping.

## Finding the block to loop: `tools/loop_optimize.py`

A client-side port of mlxcel's `POST /v1/special/scan/loop_optimize`: screen layers geometrically from captured
activations, then measure for each candidate loop the log-prob lift on teacher-forced answers and the KL
divergence on control prompts, and rank by `lift / extra_layers - 0.10 * KL`.

```sh
python tools/loop_optimize.py vllm --out result.json --widths 4,6,8 --repeats 2 --betas 0.25 --mount best_loop
```

## Tests

```sh
python tests/test_core_unit.py                 # no engine: toy transformer vs an independent reference
python tests/test_graph_unit.py [--compile]    # no engine: recorded operations vs the Python hooks, replayed
                                               # from CUDA graphs and under torch.compile (needs a GPU for those)
python tests/test_subbatch_unit.py             # no engine: graph-mode loops (sub-batch, separate visit caches)
python tests/test_tp_sim.py                    # no engine: tensor parallelism (TP=2) simulated with two threads
python tests/lp_feat.py vllm zero|kvsem|adaptive|dyn|speed|fail      # against a running server
python tests/lp_feat.py vllm batch             # vLLM offline engine (fixed batch composition)
```

The feature tests of the probing / steering / live-control part (closed-loop rules, hot attach, KV separation)
are not in this repository yet; they are run from the original development tree as a regression.
(`adaptive` and `dyn` need mlxcel direction files for one monitor: `LIVECTL_TEST_ADAPTERS`, `LIVECTL_TEST_MONITOR`.)

## Limits

* Layer loops in graph mode run as a sub-batch after the engine's own pass: a step that holds a looping request
  is as slow as the sub-batch for every request in it. SGLang: tested with the Triton attention backend and page
  size 1 (other settings are refused or untested).
* Graph mode fixes its capacities at start-up (`LIVECTL_GRAPH_*`). A profile that does not fit is refused when it
  is registered; it is not queued and the server does not re-record by itself.
* Graph mode was tested on vLLM 0.35.0 and SGLang 1.0.1 only (see `compat.md`).
* One GPU, one worker was tested. Tensor / pipeline / data parallel setups were not run (see `compat.md`,
  "Several GPUs", for what the code does under tensor parallelism and `tests/test_tp_sim.py` for a simulation).
  Graph-mode loops refuse pipeline parallelism. On SGLang 1.0.0 control calls reach a single scheduler only.
* Layer loops need a model whose decoder layers are found as `layers.<n>` and called one after another with a
  per-layer argument list; only Gemma 4 (E4B) was tested. See `compat.md` for what the adapters assume.
* `adaptive_loops` ports mlxcel's loop promotion only (not its temperature / adapter / patch actions) and needs
  the whole prompt in one prefill step.
* No authentication on `/livectl/*`.
