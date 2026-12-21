# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
livectl_vllm.patches -- the ONLY place where livectl wraps vLLM internals.

vLLM's official extension points carry most of the plugin: the `vllm.general_plugins` and
`vllm.endpoint_plugins` entry points load it, `collective_rpc` reaches the workers, requests carry their options
in `vllm_xargs` (`SamplingParams.extra_args`) and the cache namespace is the request's `cache_salt`.

Those points do not expose the forward pass itself, so the methods below are wrapped (the original is always
called; nothing is replaced).  Each wrap exists for the reason given, is checked against the running vLLM in
compat.py before it is applied, and is listed in the README so a vLLM upgrade can be reviewed against it.

Two controllers exist (see livectl_core.graph).  Which one is used is decided when the model is loaded:
`Core` (Python hooks) when vLLM runs eagerly, `GraphCore` (tensor operations that become part of the recording)
when vLLM compiles the model or captures CUDA graphs -- its default.  LIVECTL_MODE=eager|graph overrides.

  worker process (holds the model)
    GPUModelRunner.load_model       install forward hooks once the model exists, i.e. before vLLM compiles or
                                    captures anything                                  (no public "model loaded" hook)
    GPUModelRunner.add_requests     read the request's vllm_xargs                      (no per-request worker hook)
    GPUModelRunner.prepare_inputs   learn which token rows belong to which request     (not otherwise observable)
    GPUModelRunner.sample           close the pass; score / force logits               (logits processors are per
                                                                                        request and cannot stop one)
    GPUModelRunner._remove_request  drop per-request state
    Worker.compile_or_warm_up_model run the start-up self-test after warm-up
    Worker.livectl_rpc              added method, target of collective_rpc("livectl_rpc")
                                    (equivalent to passing --worker-extension-cls livectl_vllm.patches.WorkerExt)
  engine-core process
    EngineCore.preprocess_add_request  set cache_salt per profile; the client cannot opt out
    EngineCore.collective_rpc          mirror "profile -> content hash" for that namespace
    Scheduler.update_from_output       report worker-side failures (hooks not fired, unknown profile) as request
                                       errors and end requests stopped by a rule
  compile cache (graph mode only)
    vllm.compilation.caching.aot_compile_hash_factors   add a marker to the cache key, so a compiled artifact
                                    made without the recorded livectl operations is never loaded with them
                                    expected, and vice versa
"""
import json
import logging
import os

from livectl_core.compat import selftest_mode
from livectl_core.core import K_CONTROL, K_ID, K_PROFILE, REQUEST_KEYS, Core, SelfTestError, cache_namespace, \
    wants_unique_namespace
from livectl_core.graph import GraphCore, want_graph

from .compat import INPUT_BATCH_FIELDS

log = logging.getLogger("livectl")
RPC = "livectl_rpc"

CORE = Core("vllm")
_MIRROR = {}          # engine core: profile name -> {"digest", "unique"}
_LC_REQS = set()      # engine core: ids of live requests that carry livectl options
_ACKED = set()        # those the worker reported as attached
_ENGINE = [None]
_DONE = {"runner": False, "worker": False, "core": False, "sched": False, "cache": False}
_CHECKED = {"batch": False}


class WorkerExt:
    """Optional: `--worker-extension-cls livectl_vllm.patches.WorkerExt` adds the same RPC method the official way."""

    def livectl_rpc(self, payload):
        out = CORE.handle(json.loads(payload) if isinstance(payload, str) else payload)
        out["rank"] = getattr(self, "rank", 0)
        return json.dumps(out, ensure_ascii=False)


# ------------------------------------------------------------------ worker side ----

class _SamplerProxy:
    """Calls Core.apply_logits (scores, forced tokens) right before the engine's sampler."""

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)

    def __getattr__(self, k):
        return getattr(self._inner, k)

    def __setattr__(self, k, v):
        setattr(self._inner, k, v)

    def __call__(self, logits, *a, **kw):
        if CORE.has_logit_ops:
            CORE.apply_logits(logits)
        return self._inner(logits, *a, **kw)


def _req_eos(sp):
    e = getattr(sp, "eos_token_id", None)
    if e is None:
        ids = sorted(getattr(sp, "all_stop_token_ids", None) or [])
        e = ids[0] if ids else 1
    return int(e)


def _xargs(sp):
    return (getattr(sp, "extra_args", None) or {}) if sp is not None else {}


def _patch_runner():
    if _DONE["runner"]:
        return
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as R

    from .layers import VllmLayers
    o_load, o_add, o_prep, o_sample, o_remove = R.load_model, R.add_requests, R.prepare_inputs, R.sample, R._remove_request
    o_attn = R.prepare_attn

    def load_model(self, *a, **kw):
        global CORE
        r = o_load(self, *a, **kw)
        # A failure here must stop the engine: without hooks every profile would be silently ignored.
        cc = getattr(getattr(self, "vllm_config", None), "compilation_config", None)
        records = _engine_records(cc)
        if want_graph(records):
            # the hooks must be in place before vLLM compiles the model and captures CUDA graphs (warm-up)
            old, CORE = CORE, GraphCore("vllm")
            CORE.info.update({k: v for k, v in old.info.items() if k not in ("mode",)})
            info = CORE.install(self.model, max_tokens=int(self.max_num_tokens), compiled=_engine_compiles(cc))
        else:
            info = CORE.install(self.model, VllmLayers(self.model))
        CORE.info.update({"compile_mode": str(getattr(cc, "mode", None)),
                          "cudagraph_mode": str(getattr(cc, "cudagraph_mode", None)), "engine_records": records})
        log.info("livectl: %s-mode hooks installed on %d sites and %d decoder layers (%s)%s", CORE.mode,
                 info.get("n_sites", 0), info.get("n_layers", 0), info.get("model_class"),
                 " " + json.dumps(info["graph"]) if "graph" in info else "")
        return r

    def add_requests(self, scheduler_output):
        r = o_add(self, scheduler_output)       # the original first clears a stale state of the same id
        for nr in scheduler_output.scheduled_new_reqs:
            sp = nr.sampling_params
            xa = _xargs(sp)
            if any(xa.get(k) is not None for k in REQUEST_KEYS):
                CORE.add_request(nr.req_id, xa, eos=_req_eos(sp))
        return r

    def _remove_request(self, req_id):
        CORE.finish_request(req_id)
        return o_remove(self, req_id)

    def prepare_inputs(self, *a, **kw):
        ib = o_prep(self, *a, **kw)
        if CORE.req:
            if not _CHECKED["batch"]:
                miss = [f for f in INPUT_BATCH_FIELDS if not hasattr(ib, f)]
                if miss:
                    raise RuntimeError(f"livectl: vLLM input batch lacks {miss}; this vLLM version is not supported "
                                       f"(see compat.md)")
                _CHECKED["batch"] = True
            st = ib.query_start_loc_np
            pre = ib.is_prefilling_np
            before = ib.num_computed_prefill_tokens_np
            done = before + ib.num_scheduled_tokens
            rows, sub_rows = [], []
            for b, rid in enumerate(ib.req_ids):
                rs = CORE.req.get(rid)
                if rs is not None and not rs.sub_done:
                    ph, pfx = "decode", 0
                    if pre[b]:
                        ph = "prefill" if done[b] >= ib.prefill_len_np[b] else "prefill_partial"
                        pfx = int(before[b])
                    (sub_rows if rs.sub else rows).append((rid, b, int(st[b]), int(st[b + 1]), ph, pfx))
            if CORE.mode == "graph":
                CORE.sub_begin(sub_rows)
                if rows:
                    CORE.begin_pass(rows, ib.num_tokens, ib.num_tokens_after_padding, ib.num_reqs)
                else:
                    CORE.idle_pass()
            else:
                CORE.begin_pass(rows, ib.num_tokens, ib.num_tokens_after_padding, ib.num_reqs)
        elif CORE.batch is not None or CORE.loop.lp is not None:
            CORE.abort_pass()
        return ib

    def prepare_attn(self, input_batch):
        r = o_attn(self, input_batch)
        if CORE.mode == "graph" and CORE.subrun is not None:
            CORE.subrun.saved_attn = r          # the sub-batch builds its attention metadata from these
        return r

    def sample(self, hidden_states, input_batch, grammar_output):
        if CORE.batch is not None:
            CORE.end_pass()
        if CORE.mode == "graph" and CORE._sub_rows:
            cu = input_batch.cu_num_logits_np
            CORE.sub_run(input_batch, hidden_states, lambda b: int(cu[b + 1]) - 1)
        if CORE.has_logit_ops and not isinstance(self.sampler, _SamplerProxy):
            self.sampler = _SamplerProxy(self.sampler)
        return o_sample(self, hidden_states, input_batch, grammar_output)

    R.load_model, R.add_requests, R.prepare_inputs, R.sample, R._remove_request, R.prepare_attn = \
        load_model, add_requests, prepare_inputs, sample, _remove_request, prepare_attn
    _DONE["runner"] = True


def _attach_sub(runner):
    """Graph mode: the eager controller for sub-batch requests (layer loops; see subrun.py).  Installed after
    warm-up, i.e. after vLLM compiled and captured, so its Python hooks are not part of any recording."""
    from .subrun import PoolLayers, SubRunner, pool_tokens
    pc = getattr(runner.vllm_config, "parallel_config", None)
    if int(getattr(pc, "pipeline_parallel_size", 1) or 1) > 1:
        # a loop block may span pipeline stages; the sub-batch runs the whole layer stack in one process
        CORE.sub_unavailable = "graph-mode layer loops do not support pipeline parallelism (pipeline_parallel_size > 1)"
        log.warning("livectl: %s", CORE.sub_unavailable)
        return
    layers = PoolLayers(runner.model, runner, pool_tokens())
    sub = Core("vllm")
    sub.install(runner.model, layers)
    CORE.attach_sub(sub, SubRunner(runner, sub, layers))
    log.info("livectl: graph-mode sub-batch attached (%d layers, pool %s)", sub.loop.n,
             json.dumps(CORE.subrun.describe()))


def _patch_worker():
    if _DONE["worker"]:
        return
    from vllm.v1.worker.gpu_worker import Worker
    o_warm = Worker.compile_or_warm_up_model

    def compile_or_warm_up_model(self, *a, **kw):
        r = o_warm(self, *a, **kw)
        mode = selftest_mode()
        if mode != "off":
            runner = self.model_runner
            # (label, tokens, uniform decode).  In graph mode both kinds of recording are exercised: a batch of
            # one-token decodes replays the FULL CUDA graph; a batch whose requests have different token counts
            # (vLLM's dummy batch becomes one as soon as it has more tokens than request slots) takes the
            # compiled / PIECEWISE path.
            kinds = [("forward", 8, False)]
            if CORE.mode == "graph":
                kinds = [("decode", 4, True)]
                n_mixed = min(int(runner.max_num_reqs) + 8, int(runner.max_num_tokens))
                if n_mixed > int(runner.max_num_reqs):
                    kinds.append(("mixed", n_mixed, False))
            for label, n, uniform in kinds:
                def run(n=n, uniform=uniform):
                    runner._dummy_run(n, skip_eplb=True, uniform_decode=uniform)
                try:
                    rep = CORE.selftest(run)
                    CORE.info.setdefault("selftest_passes", {})[label] = True
                    log.info("livectl: self-test passed (%s) %s", label, json.dumps(rep))
                except SelfTestError as e:
                    CORE.info.setdefault("selftest_passes", {})[label] = False
                    CORE.abort_pass()
                    if mode == "strict":
                        raise
                    log.error("%s", e)
        if CORE.mode == "graph" and os.environ.get("LIVECTL_GRAPH_LOOPS", "1") != "0":
            _attach_sub(self.model_runner)
        return r

    Worker.compile_or_warm_up_model = compile_or_warm_up_model
    if not hasattr(Worker, RPC):
        setattr(Worker, RPC, WorkerExt.livectl_rpc)
    _DONE["worker"] = True


# -------------------------------------------------------------- engine-core side ----

def _patch_core():
    if _DONE["core"]:
        return
    from vllm.v1.engine.core import EngineCore as E
    o_pre, o_rpc = E.preprocess_add_request, E.collective_rpc

    # The plugin is loaded inside EngineCore.__init__, so wrapping __init__ would be too late: the engine object
    # is picked up on the first call instead.
    def preprocess_add_request(self, request):
        _ENGINE[0] = self
        try:
            xa = _xargs(request.sampling_params)
            name, lcid = xa.get(K_PROFILE), xa.get(K_ID)
            m = _MIRROR.get(name) if name else None
            unique = wants_unique_namespace(xa, bool(m and m.get("unique")))
            new = cache_namespace(name, m.get("digest") if m else None,
                                  request.request_id if unique else None, request.cache_salt)
            if new != request.cache_salt:
                request.cache_salt = new
                request.block_hashes = None      # hashes computed by the front end used the old salt
            if any(xa.get(k) is not None for k in REQUEST_KEYS):
                _LC_REQS.add(request.request_id)
        except Exception:
            log.exception("livectl: could not set the cache namespace")
            raise
        return o_pre(self, request)

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        _ENGINE[0] = self
        res = o_rpc(self, method, timeout, args, kwargs)
        if method == RPC:
            try:
                p = json.loads(args[0])
                r0 = json.loads(res[0])
                if r0.get("ok"):
                    if p.get("op") == "register":
                        _MIRROR[r0["result"]["name"]] = {"digest": r0["result"]["digest"],
                                                         "unique": r0["result"].get("unique_namespace", False)}
                    elif p.get("op") == "unregister":
                        _MIRROR.pop(p.get("name"), None)
            except Exception:
                log.exception("livectl: could not update the profile table")
        return res

    E.preprocess_add_request, E.collective_rpc = preprocess_add_request, collective_rpc
    _DONE["core"] = True


def _take_events():
    eng = _ENGINE[0]
    failed, stops = {}, {}
    if eng is None:
        return failed, stops
    res = eng.model_executor.collective_rpc(RPC, args=(json.dumps({"op": "take_events"}),))
    for r in res:
        r = json.loads(r)
        if r.get("ok"):
            failed.update(r["result"]["failed"])
            stops.update(r["result"]["stops"])
            _ACKED.update(r["result"].get("acks") or ())
    return failed, stops


def _patch_scheduler():
    if _DONE["sched"]:
        return
    from vllm.v1.core.sched.scheduler import Scheduler as S
    o_upd = S.update_from_output

    def update_from_output(self, scheduler_output, model_runner_output):
        failed, stops = _take_events() if _LC_REQS else (None, None)
        outs = o_upd(self, scheduler_output, model_runner_output)
        if stops:
            # stopped by a rule or by live control: if EOS already ended it, only record why; otherwise
            # (e.g. ignore_eos) end it here
            from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
            from vllm.v1.request import RequestStatus
            for rid, by in stops.items():
                why = "livectl:" + str(by)
                done = False
                for eco in outs.values():
                    for o in eco.outputs:
                        if o.request_id == rid and o.finish_reason is not None:
                            o.stop_reason = why
                            done = True
                req = self.requests.get(rid)
                if not done and req is not None and not req.is_finished():
                    ci = req.client_index
                    self.finish_requests(rid, RequestStatus.FINISHED_STOPPED)
                    o = EngineCoreOutput(request_id=rid, new_token_ids=[], finish_reason=FinishReason.STOP, stop_reason=why)
                    if ci in outs:
                        outs[ci].outputs.append(o)
                    else:
                        outs[ci] = EngineCoreOutputs(outputs=[o])
                    _LC_REQS.discard(rid)
        if _LC_REQS:
            # a request asked for livectl options, produced output, and the worker never reported attaching it:
            # it was silently ignored somewhere, so fail it
            for eco in outs.values():
                for o in eco.outputs:
                    rid = o.request_id
                    if rid in _LC_REQS and rid not in _ACKED and (o.new_token_ids or o.finish_reason is not None) \
                            and (failed is None or rid not in failed):
                        failed = failed if failed is not None else {}
                        failed[rid] = ("livectl_not_attached",
                                       "livectl: the worker did not attach this request (its options were ignored)")
            for eco in outs.values():
                for o in eco.outputs:
                    if o.finish_reason is not None:
                        _LC_REQS.discard(o.request_id)
                        _ACKED.discard(o.request_id)
            if len(_LC_REQS) > 64:
                _LC_REQS.intersection_update(self.requests.keys())
            if len(_ACKED) > 4096:
                _ACKED.intersection_update(self.requests.keys())
        if failed:
            from vllm.outputs import RequestError
            from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
            from vllm.v1.request import RequestStatus
            for rid, (code, msg) in failed.items():
                err = RequestError(code=code, message=msg)
                placed = False
                for eco in outs.values():
                    keep = []
                    for o in eco.outputs:
                        if o.request_id != rid:
                            keep.append(o)
                        elif o.finish_reason is not None and not placed:
                            # it ended by itself in this step: turn that output into the error, emit no token
                            o.new_token_ids, o.new_logprobs, o.stop_reason = [], None, None
                            o.finish_reason, o.error = FinishReason.ERROR, err
                            keep.append(o)
                            placed = True
                    eco.outputs = keep
                if not placed:
                    req = self.requests.get(rid)
                    if req is not None and not req.is_finished():
                        ci = req.client_index
                        self.finish_requests(rid, RequestStatus.FINISHED_ERROR)
                        o = EngineCoreOutput(request_id=rid, new_token_ids=[], finish_reason=FinishReason.ERROR, error=err)
                        if ci in outs:
                            outs[ci].outputs.append(o)
                        else:
                            outs[ci] = EngineCoreOutputs(outputs=[o])
                _LC_REQS.discard(rid)
        return outs

    S.update_from_output = update_from_output
    _DONE["sched"] = True


def _engine_compiles(cc):
    """True when vLLM traces the model with torch.compile."""
    mode = getattr(cc, "mode", None)
    return mode is not None and getattr(mode, "name", str(mode)) not in ("NONE", "0")


def _engine_records(cc):
    """True when vLLM compiles the model or captures CUDA graphs (its default), i.e. Python hooks would not run."""
    if cc is None:
        return False
    cg = getattr(cc, "cudagraph_mode", None)
    graphs = cg is not None and getattr(cg, "name", str(cg)) != "NONE"
    return bool(_engine_compiles(cc) or graphs)


def _patch_compile_cache():
    """vLLM keys its compile cache by environment and configuration, not by the hooks present on the model.
    Without a marker, an artifact compiled with the recorded livectl operations would be loaded by a server
    started without the plugin (and the other way round)."""
    if _DONE["cache"]:
        return
    from vllm.compilation import caching
    o_factors = caching.aot_compile_hash_factors

    def aot_compile_hash_factors(vllm_config):
        factors = o_factors(vllm_config)
        if CORE.mode == "graph" and CORE.cfg is not None:
            factors = list(factors) + [CORE.cfg.marker()]
        return factors

    caching.aot_compile_hash_factors = aot_compile_hash_factors
    _DONE["cache"] = True


def apply_all():
    errs = []
    for fn in (_patch_runner, _patch_worker, _patch_core, _patch_scheduler, _patch_compile_cache):
        try:
            fn()
        except Exception as e:
            log.exception("livectl: %s failed", fn.__name__)
            errs.append(f"{fn.__name__}: {type(e).__name__}: {e}")
    if errs:
        raise RuntimeError("livectl: could not attach to vLLM -- " + "; ".join(errs))
