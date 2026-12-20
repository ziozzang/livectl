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

> **Status: research tool.** It works in the engines' *eager* mode only (no torch.compile / CUDA graphs), which is
> several times slower than their default serving mode. In the default mode the plugin refuses to start (or, if
> told to start anyway, answers profile requests with an error) — it never silently ignores a profile.

## Layout

| path | distribution | what |
|---|---|---|
| `core/` | `livectl-core` | engine-independent controller: profiles, probes, rules, loops, self-test, HTTP routes |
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
# vLLM (tested: 0.34.0, 0.35.0)
VLLM_PLUGINS=livectl vllm serve google/gemma-4-E4B-it --dtype bfloat16 \
    --enforce-eager --optimization-level 0

# SGLang (tested: 1.0.0, 1.0.1)
python -m sglang.launch_server --model-path google/gemma-4-E4B-it \
    --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled
```

At start-up the plugin

1. **checks the engine**: the version must be in the tested range and every internal symbol the adapter touches
   must exist with the expected parameters (`compat.md` lists them). Otherwise it stops with an
   `IncompatibleEngine` error naming what is missing. `LIVECTL_ALLOW_UNTESTED=1` accepts an untested version
   *if* all symbols check out.
2. **runs a self-test** on a real forward pass: every probe site and decoder layer must be called once and in
   order; a small steering at one site must change the later sites; a small test loop must re-run its layers and
   change what follows. If not, start-up fails. `LIVECTL_SELFTEST=warn` starts anyway (profile requests then
   fail with HTTP 500), `off` skips the test. (On SGLang the self-test runs on the first prefill pass and the
   first decode pass, i.e. during the launch warm-up request.)

`GET /livectl/status` shows the result of both.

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

## How looping works here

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
python tests/lp_feat.py vllm zero|kvsem|adaptive|dyn|speed|fail      # against a running server
python tests/lp_feat.py vllm batch             # vLLM offline engine (fixed batch composition)
```

The feature tests of the probing / steering / live-control part (closed-loop rules, hot attach, KV separation)
are not in this repository yet; they are run from the original development tree as a regression.
(`adaptive` and `dyn` need mlxcel direction files for one monitor: `LIVECTL_TEST_ADAPTERS`, `LIVECTL_TEST_MONITOR`.)

## Limits

* Eager mode only (see Status). A graph-safe variant would have to express probes and loops as tensor
  operations inside the captured graph.
* One GPU, one worker was tested. Tensor / pipeline / data parallel setups were not. On SGLang 1.0.0 control
  calls reach a single scheduler only (see `compat.md`).
* Layer loops need a model whose decoder layers are found as `layers.<n>` and called one after another with a
  per-layer argument list; only Gemma 4 (E4B) was tested. See `compat.md` for what the adapters assume.
* `adaptive_loops` ports mlxcel's loop promotion only (not its temperature / adapter / patch actions) and needs
  the whole prompt in one prefill step.
* No authentication on `/livectl/*`.
