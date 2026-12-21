# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
`sglang.srt.plugins` entry point.  SGLang calls `register()` once in every process (main, scheduler,
detokenizer).  All method wrapping goes through SGLang's official `HookRegistry`; nothing is monkeypatched.

Two controllers exist (see livectl_core.graph).  `Core` (Python hooks) is used when SGLang runs eagerly,
`GraphCore` (tensor operations that become part of the recording) when it captures CUDA graphs for prefill or
decode -- its default.  LIVECTL_MODE=eager|graph overrides.

  scheduler process (holds the model; one per rank)
    Scheduler.handle_generate_request  BEFORE  read custom_params; force the cache namespace (extra_key)
    ModelRunner.init_cuda_graphs       BEFORE  graph mode: install the hooks before anything is captured
    ModelRunner.forward                AROUND  eager mode: install hooks on the first pass; self-test on the
                                               first prefill and the first decode pass; map token rows to
                                               requests; close the pass
    ModelRunner.sample                 AROUND  score / force logits
    Scheduler.process_batch_result     BEFORE  turn failures (hooks not fired, unknown profile) into aborted
                                               requests; AFTER: drop finished requests
    Scheduler.handle_rpc_request       AROUND  control calls (RpcReqInput method="livectl"), sent to every rank
  main process (HTTP server)
    /livectl/* routes on the FastAPI app (forwarded with tokenizer_manager.rpc_communicator)

Request example:
  POST /v1/completions {"prompt": "...", "custom_params": {"lc_profile": "joy_guard", "lc_id": "r1"}}
"""
import json
import logging
import multiprocessing
import os
import sys
import threading
from http import HTTPStatus

from livectl_core import compat as _compat
from livectl_core.core import K_ID, K_PROFILE, REQUEST_KEYS, Core, SelfTestError, cache_namespace, \
    wants_unique_namespace
from livectl_core.graph import GraphCore, want_graph

from .compat import SYMBOLS, TESTED

log = logging.getLogger("livectl")
RPC = "livectl"
CORE = Core("sglang")
_ST = {"registered": False, "routes": False, "selftest": set(), "report": None}
_ZMQ_LOCK = threading.Lock()


# -------------------------------------------------------------- scheduler side ----

def _before_generate(self, recv_req, *args, **kwargs):
    try:
        sp = getattr(recv_req, "sampling_params", None)
        cp = getattr(sp, "custom_params", None) or {}
        name = cp.get(K_PROFILE)
        prof = CORE.profiles.get(name) if name else None
        unique = wants_unique_namespace(cp, bool(prof is not None and prof.unique_ns))
        new = cache_namespace(name, prof.digest if prof is not None else None,
                              recv_req.rid if unique else None, recv_req.extra_key)
        if new != recv_req.extra_key:
            recv_req.extra_key = new
        if any(cp.get(k) is not None for k in REQUEST_KEYS):
            eos = getattr(getattr(self, "tokenizer", None), "eos_token_id", None)
            if eos is None:
                ids = getattr(getattr(self, "model_config", None), "hf_eos_token_id", None)
                eos = min(ids) if ids else 1
            CORE.add_request(recv_req.rid, cp, eos=int(eos))
    except Exception:
        log.exception("livectl: could not attach the request")
        raise
    return None


def _engine_records(sa):
    """True when SGLang captures CUDA graphs for prefill or decode (its default), i.e. Python hooks would not run
    on replay.  Only "both phases explicitly disabled" counts as eager."""
    if sa is None:
        return True
    if getattr(sa, "disable_cuda_graph", False):
        return False
    dec = str(getattr(sa, "cuda_graph_backend_decode", None)).lower()
    pre = str(getattr(sa, "cuda_graph_backend_prefill", None)).lower()
    return not (dec == "disabled" and pre == "disabled")


def _max_token_rows(runner, sa):
    """Upper bound of token rows in one forward pass (prefill batch or decode batch)."""
    vals = [getattr(sa, k, None) for k in ("max_prefill_tokens", "chunked_prefill_size", "max_running_requests")]
    vals.append(getattr(runner, "max_running_requests", None))
    return max([int(v) for v in vals if isinstance(v, int) and v > 0] + [4096]) + 4096


def _install(runner):
    global CORE
    # A failure here must stop the scheduler: without hooks every profile would be silently ignored.
    sa = getattr(runner, "server_args", None)
    records = _engine_records(sa)
    if want_graph(records):
        old, CORE = CORE, GraphCore("sglang")
        CORE.info.update({k: v for k, v in old.info.items() if k != "mode"})
        # SGLang's torch.compile based backend ("tc_piecewise") traces the hook; the others execute it while
        # capturing
        backends = str(getattr(sa, "cuda_graph_backend_decode", "")) + str(getattr(sa, "cuda_graph_backend_prefill", ""))
        info = CORE.install(runner.model, max_tokens=_max_token_rows(runner, sa),
                            compiled="piecewise" in backends.lower())
    else:
        from .layers import SglLayers
        info = CORE.install(runner.model, SglLayers(runner.model, runner))
    CORE.info.update({"cuda_graph_decode": str(getattr(sa, "cuda_graph_backend_decode", None)),
                      "cuda_graph_prefill": str(getattr(sa, "cuda_graph_backend_prefill", None)),
                      "engine_records": records, "compat": _ST["report"]})
    log.info("livectl: %s-mode hooks installed on %d sites and %d decoder layers (%s)%s", CORE.mode,
             info.get("n_sites", 0), info.get("n_layers", 0), info.get("model_class"),
             " " + json.dumps(info["graph"]) if "graph" in info else "")


def _before_init_graphs(self, *args, **kwargs):
    """Graph mode: the recorded operations must be on the model before SGLang captures its CUDA graphs.
    (Eager mode keeps installing on the first forward pass, when the KV pools the layer loops need exist.)"""
    if not CORE.installed and want_graph(_engine_records(getattr(self, "server_args", None))):
        _install(self)
    return None


def _after_init_graphs(result, self, *args, **kwargs):
    """Graph mode: attach the eager controller for sub-batch requests (layer loops; see subrun.py) once SGLang has
    captured its CUDA graphs, so its Python hooks are not part of any recording."""
    if CORE.mode == "graph" and CORE.sub is None and os.environ.get("LIVECTL_GRAPH_LOOPS", "1") != "0":
        sa = getattr(self, "server_args", None)
        if int(getattr(sa, "pp_size", 1) or 1) > 1:
            CORE.sub_unavailable = "graph-mode layer loops do not support pipeline parallelism (pp_size > 1)"
            log.warning("livectl: %s", CORE.sub_unavailable)
            return None
        from .subrun import SglPoolLayers, SubRunner
        layers = SglPoolLayers(self.model, self)
        sub = Core("sglang")
        sub.install(self.model, layers)
        CORE.attach_sub(sub, SubRunner(self, sub, layers))
        log.info("livectl: graph-mode sub-batch attached (%d layers, %s)", sub.loop.n,
                 json.dumps(CORE.subrun.describe()))
    return None


def _selftest(orig, runner, forward_batch, a, kw):
    """Runs on the first forward pass of each kind -- prefill ("extend") and decode -- which SGLang's start-up
    warm-up request provides: the same batch is run three more times (plain, lightly steered, with a small layer
    loop) before the real pass, which then rewrites the KV entries.  Both kinds are tested because SGLang can run
    one of them eagerly and replay a CUDA graph for the other (1.0.0 does so by default).  A failure raises inside
    the scheduler, so the server does not come up."""
    kind = "decode" if forward_batch.forward_mode.is_decode() else "extend"
    if kind in _ST["selftest"]:
        return
    _ST["selftest"].add(kind)
    mode = _compat.selftest_mode()
    if mode == "off":
        return
    try:
        rep = CORE.selftest(lambda: orig(runner, forward_batch, *a, **kw))
        CORE.info.setdefault("selftest_passes", {})[kind] = True
        log.info("livectl: self-test passed (%s) %s", kind, json.dumps(rep))
    except SelfTestError as e:
        CORE.info.setdefault("selftest_passes", {})[kind] = False
        CORE.abort_pass()
        if mode == "strict":
            raise
        log.error("%s", e)


def _around_forward(orig, self, forward_batch, *a, **kw):
    if not CORE.installed:
        _install(self)
    if len(_ST["selftest"]) < 2:
        _selftest(orig, self, forward_batch, a, kw)
    active = False
    if CORE.req:
        rids = getattr(forward_batch, "rids", None) or []
        if any(r in CORE.req for r in rids):
            decode = forward_batch.forward_mode.is_decode()
            pfx = None
            if decode:
                ends = list(range(1, len(rids) + 1))
            else:
                lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
                if lens is None:
                    lens = forward_batch.extend_seq_lens.tolist()
                ends, o = [], 0
                for n in lens:
                    o += int(n)
                    ends.append(o)
                pfx = getattr(forward_batch, "extend_prefix_lens_cpu", None)
                if pfx is None and getattr(forward_batch, "extend_prefix_lens", None) is not None:
                    pfx = forward_batch.extend_prefix_lens.tolist()
            T = ends[-1] if ends else 0
            rows, sub_rows, s = [], [], 0
            fin = getattr(forward_batch, "extend_is_final_cpu", None)
            for i, r in enumerate(rids):
                rs = CORE.req.get(r)
                if rs is not None and not rs.sub_done:
                    ph = "decode" if decode else ("prefill" if fin is None or fin[i] else "prefill_partial")
                    (sub_rows if rs.sub else rows).append((r, i, s, ends[i], ph,
                                                           int(pfx[i]) if pfx is not None else 0))
                s = ends[i]
            if CORE.mode == "graph":
                CORE.sub_begin(sub_rows)
                if rows:
                    CORE.begin_pass(rows, T, T, len(rids))
                else:
                    CORE.idle_pass()
                active = CORE.batch is not None or bool(sub_rows)
            else:
                CORE.begin_pass(rows, T, T, len(rids))
                active = CORE.batch is not None
    if not active:
        if CORE.batch is not None or CORE.loop.lp is not None:
            CORE.abort_pass()
        return orig(self, forward_batch, *a, **kw)
    try:
        out = orig(self, forward_batch, *a, **kw)
    except BaseException:
        CORE.abort_pass()
        if CORE.mode == "graph":
            CORE.sub_begin([])
        raise
    if CORE.batch is not None:
        CORE.end_pass()
    if CORE.mode == "graph" and CORE._sub_rows:
        lo = getattr(out, "logits_output", out)
        CORE.sub_run(forward_batch, lo.next_token_logits, lambda b: b)
    return out


def _around_sample(orig, self, logits_output, forward_batch, *a, **kw):
    if CORE.has_logit_ops:
        CORE.apply_logits(logits_output.next_token_logits)
    return orig(self, logits_output, forward_batch, *a, **kw)


def _before_result(self, batch, result, *a, **kw):
    if CORE.req:
        # a result of this request was produced but we never saw its forward pass (the wrap did not run): fail it
        for req in batch.reqs:
            rs = CORE.req.get(req.rid)
            if rs is not None and rs.prof is not None and rs.failed is None and not rs.sub_done:
                if CORE.observed(rs) <= rs.seen:
                    CORE._fail(rs, "livectl_hook_not_fired",
                               "livectl: the forward pass of this request was not observed")
                rs.seen += 1
    if CORE.failed or CORE.stops:
        from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_MATCHED_STR
        failed, stops = CORE.take_failed(), CORE.take_stops()
        for req in batch.reqs:
            f = failed.pop(req.rid, None)
            if f is not None:
                code, msg = f
                st = HTTPStatus.BAD_REQUEST if code == "validation_error" else HTTPStatus.INTERNAL_SERVER_ERROR
                req.request_finish(FINISH_ABORT(msg, st, code))
                stops.pop(req.rid, None)
                continue
            by = stops.pop(req.rid, None)
            if by is not None and not req.finished():
                req.request_finish(FINISH_MATCHED_STR(matched="livectl:" + str(by)))   # shows up as matched_stop
        CORE.failed.update(failed)        # requests not in this batch: next time
        CORE.stops.update(stops)
    return None


def _after_result(result, self, batch, *a, **kw):
    if CORE.req:
        for req in batch.reqs:
            if req.rid in CORE.req and req.finished():
                CORE.finish_request(req.rid)
    return None


def _after_abort(result, self, recv_req, *a, **kw):
    """Release tracked state and extra-pass KV slots for requests aborted while queued or retracted (running
    requests stay in running_batch until process_batch_result finishes them)."""
    if CORE.req:
        live = set()
        for q in (getattr(self, "waiting_queue", None) or (),
                  getattr(getattr(self, "running_batch", None), "reqs", None) or (),
                  getattr(getattr(self, "cur_batch", None), "reqs", None) or ()):
            for r in q:
                rid = getattr(r, "rid", None)
                if rid is not None:
                    live.add(rid)
        for rid in list(CORE.req):
            if rid not in live:
                CORE.finish_request(rid)
    return None


def _around_rpc(orig, self, recv_req, *a, **kw):
    if getattr(recv_req, "method", None) != RPC:
        return orig(self, recv_req, *a, **kw)
    from sglang.srt.managers.io_struct import RpcReqOutput
    try:
        payload = json.loads((recv_req.parameters or {}).get("payload") or "{}")
        out = CORE.handle(payload)
    except Exception as e:
        out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    out["rank"] = getattr(self, "tp_rank", 0)
    return RpcReqOutput(success=True, message=json.dumps(out, ensure_ascii=False))


# ------------------------------------------------------------------ main side ----
#
# Control calls go from the HTTP process to the scheduler(s) as `RpcReqInput(method="livectl")`.
#   SGLang >= 1.0.1: `tokenizer_manager.rpc_communicator` fans the request out to every scheduler and gathers
#                    the answers (the mechanism behind `TokenizerManager.collective_rpc`).
#   SGLang 1.0.0:    the tokenizer manager has no RPC communicator.  The scheduler still listens on the ZMQ
#                    address `port_args.rpc_ipc_name` (the channel `Engine.collective_rpc` uses), which nobody
#                    binds in HTTP-server mode.  We bind it and talk to it directly.  Only one scheduler answers,
#                    so on 1.0.0 control calls are limited to single-scheduler deployments.

def _rpc_transport():
    """Which control transport this SGLang offers: 'communicator', 'zmq', or None."""
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    if hasattr(TokenizerManager, "collective_rpc"):
        return "communicator"
    try:
        from sglang.srt.managers.io_struct import sock_recv, sock_send  # noqa: F401
        from sglang.srt.utils.network import get_zmq_socket  # noqa: F401
    except Exception:
        return None
    return "zmq" if hasattr(TokenizerManager, "init_ipc_channels") else None


def _before_init_ipc(self, port_args, *a, **kw):
    _ST["port_args"] = port_args
    return None


def _zmq_call(obj, timeout_ms=60000):
    import zmq
    from sglang.srt.managers.io_struct import sock_recv, sock_send
    from sglang.srt.utils.network import get_zmq_socket
    with _ZMQ_LOCK:
        if _ST.get("rpc_sock") is None:
            pa = _ST.get("port_args")
            if pa is None or not getattr(pa, "rpc_ipc_name", None):
                raise RuntimeError("the scheduler RPC address is unknown (TokenizerManager.init_ipc_channels was not seen)")
            _ST["rpc_sock"] = get_zmq_socket(zmq.Context(1), zmq.DEALER, pa.rpc_ipc_name, True)
        sock = _ST["rpc_sock"]
        while sock.poll(0):                 # drop a late answer of an earlier call that timed out
            sock_recv(sock)
        sock_send(sock, obj)
        if not sock.poll(timeout_ms):
            raise TimeoutError("the scheduler did not answer the control call")
        return sock_recv(sock)


async def rpc_via_tokenizer_manager(tm, payload):
    import asyncio

    from sglang.srt.managers.io_struct import RpcReqInput
    obj = RpcReqInput(method=RPC, parameters={"payload": json.dumps(payload, ensure_ascii=False)})
    if hasattr(tm, "rpc_communicator"):
        tm.auto_create_handle_loop()
        res = await tm.rpc_communicator(obj)
    else:
        res = [await asyncio.get_running_loop().run_in_executor(None, _zmq_call, obj)]
    out = []
    for r in res:
        try:
            out.append(json.loads(r.message))
        except Exception:
            out.append({"ok": False, "error": f"unreadable worker answer: {str(r.message)[:200]}"})
    return out


def _add_routes():
    if _ST["routes"]:
        return
    from livectl_core.http import VirtualModelMiddleware, build_router
    from sglang.srt.entrypoints import http_server

    async def rpc(payload):
        return await rpc_via_tokenizer_manager(http_server.get_global_state().tokenizer_manager, payload)

    http_server.app.include_router(build_router(rpc, "sglang"))
    http_server.app.add_middleware(VirtualModelMiddleware, engine="sglang")
    _ST["routes"] = True


def _fatal(msg):
    """SGLang logs an exception raised by a plugin and keeps starting -- the server would then run without livectl
    and silently ignore every profile.  Exiting the process is the only way to make the problem stop the launch."""
    log.critical("%s", msg)
    print(msg, file=sys.stderr, flush=True)
    raise SystemExit(msg)


def register():
    if not _ST["registered"]:
        import sglang
        try:
            _ST["report"] = _compat.check("SGLang", sglang.__version__, TESTED, SYMBOLS)
        except _compat.IncompatibleEngine as e:
            _fatal(str(e))
        log.info("livectl: SGLang %s accepted (%d internal symbols checked)", sglang.__version__, len(SYMBOLS))
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        S = "sglang.srt.managers.scheduler.Scheduler."
        M = "sglang.srt.model_executor.model_runner.ModelRunner."
        HookRegistry.register(S + "handle_generate_request", _before_generate, HookType.BEFORE)
        HookRegistry.register(S + "process_batch_result", _before_result, HookType.BEFORE)
        HookRegistry.register(S + "process_batch_result", _after_result, HookType.AFTER)
        from sglang.srt.managers.scheduler import Scheduler as _Sched
        if hasattr(_Sched, "handle_abort_request"):
            try:
                HookRegistry.register(S + "handle_abort_request", _after_abort, HookType.AFTER)
            except Exception:
                pass
        HookRegistry.register(S + "handle_rpc_request", _around_rpc, HookType.AROUND)
        HookRegistry.register(M + "init_cuda_graphs", _before_init_graphs, HookType.BEFORE)
        HookRegistry.register(M + "init_cuda_graphs", _after_init_graphs, HookType.AFTER)
        HookRegistry.register(M + "forward", _around_forward, HookType.AROUND)
        HookRegistry.register(M + "sample", _around_sample, HookType.AROUND)
        _ST["registered"] = True
    if multiprocessing.current_process().name == "MainProcess" or "sglang.srt.entrypoints.http_server" in sys.modules:
        if not _ST.get("transport"):
            try:
                _ST["transport"] = _rpc_transport()
            except Exception as e:
                _fatal(f"livectl: could not inspect SGLang's control-call transport ({type(e).__name__}: {e})")
            if _ST["transport"] is None:
                _fatal("livectl: this SGLang offers neither TokenizerManager.collective_rpc nor the ZMQ RPC channel "
                       "(PortArgs.rpc_ipc_name); control calls would not reach the scheduler. See compat.md.")
            if _ST["transport"] == "zmq":
                from sglang.srt.plugins.hook_registry import HookRegistry, HookType
                HookRegistry.register("sglang.srt.managers.tokenizer_manager.TokenizerManager.init_ipc_channels",
                                      _before_init_ipc, HookType.BEFORE)
            log.info("livectl: control calls use the '%s' transport", _ST["transport"])
        try:
            _add_routes()
        except Exception as e:          # without the routes no profile can be registered
            _fatal(f"livectl: could not add the /livectl routes to the SGLang HTTP server ({type(e).__name__}: {e})")
