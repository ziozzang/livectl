# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
livectl_core.loops -- per-request layer looping ("loop engineering").

A *loop* re-runs a contiguous block of decoder layers ``[start, end)`` several
times inside one forward pass, so an N-layer model behaves like a deeper one
without touching its weights.  The semantics follow mlxcel's
``LayerLoopSpec`` / ``expand_layer_loops`` / ``PseudoMhcState``:

* visit order: ``0 .. end-1, (start .. end-1) x (repeats-1), end .. N-1``
* optional mixing between passes (``mhc_beta``, modes ``birkhoff`` / ``anchor``)
* optional sharpening of the first-pass block update (``sharpen_eps`` /
  ``sharpen_gain``)
* **every visit owns its own KV cache** -- pass ``p`` of a layer attends to the
  keys/values that pass ``p`` wrote for the earlier tokens.

How it is executed here
-----------------------
The engine keeps running its own layer loop.  We only register PyTorch forward
hooks on the decoder-layer modules.  When the engine finishes the last layer of
a block, the hook re-invokes the block's layer modules (with the arguments the
engine used for them) and returns the looped hidden state as that layer's
output.  No engine function is replaced.

Batches
-------
The engine runs all requests of a batch in one tensor.  A repeat pass is
therefore computed for every row, and the result is merged back with
``torch.where`` only for the token rows of requests that asked for this loop.
Rows of other requests keep their value bit for bit.  The repeat pass writes
keys/values into a cache tensor that only looping requests ever read.

Layers that read another layer's KV cache (Gemma 4 "KV-shared" layers) must
read the copy written by the *latest committed visit* of that layer, which can
differ between rows of a batch.  Such a layer is then executed once per group
of rows and merged.
"""
import math
import os
import time

import numpy as np
import torch

MAX_REPEATS = 8          # same clamp as mlxcel
_EPS = 1e-6


class LoopError(ValueError):
    pass


# ------------------------------------------------------------------ specs ----

def _fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))


def normalize_loops(raw, n_layers, max_key="repeats"):
    """Validate a list of loop dicts and return (active blocks, dropped notes).

    Mirrors mlxcel (registry.rs ``expand_layer_loops`` and pseudo_mhc.rs
    ``from_specs``) with one deliberate difference: a schedule longer than the
    virtual-depth cap is *rejected* here, where mlxcel silently truncates it.
    """
    if raw is None:
        return [], []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        raise LoopError("layer loops must be a list of objects")
    blocks, dropped = [], []
    for i, s in enumerate(raw):
        if not isinstance(s, dict):
            raise LoopError(f"loop #{i} is not an object")
        unknown = set(s) - {"start", "end", "repeats", "max_repeats", "mhc_beta", "mhc_mode", "sharpen_eps",
                            "sharpen_gain", "name"}
        if unknown:
            raise LoopError(f"loop #{i}: unknown keys {sorted(unknown)}")
        try:
            start, end = int(s["start"]), int(s["end"])
            reps = int(s.get(max_key, s.get("repeats", 2)))
        except (KeyError, TypeError, ValueError):
            raise LoopError(f"loop #{i}: integer 'start' and 'end' are required")
        if start < 0 or end < 0 or reps < 0:
            raise LoopError(f"loop #{i}: negative values are not allowed")
        start, end = min(start, n_layers), min(end, n_layers)
        eps, gain = s.get("sharpen_eps"), s.get("sharpen_gain")
        has_eps = _fin(eps) and abs(eps) > _EPS
        has_gain = _fin(gain) and gain > 0 and abs(gain - 1.0) > _EPS
        sharpen = None
        if has_eps or has_gain:
            sharpen = (float(eps) if _fin(eps) else 0.0, float(gain) if (_fin(gain) and gain > 0) else 1.0)
        reps = min(reps, MAX_REPEATS)
        if not (start < end and (reps > 1 or (reps == 1 and sharpen is not None))):
            dropped.append({"index": i, "reason": "no-op (empty range, or repeats <= 1 without sharpening)"})
            continue
        beta = s.get("mhc_beta")
        beta = float(beta) if (reps > 1 and _fin(beta) and 0.0 < beta < 1.0 - _EPS) else None
        mode = "anchor" if str(s.get("mhc_mode") or "").lower() == "anchor" else "birkhoff"
        blocks.append({"start": start, "end": end, "repeats": reps, "mhc_beta": beta,
                       "mhc_mode": mode if beta is not None else None,
                       "sharpen_eps": sharpen[0] if sharpen else None, "sharpen_gain": sharpen[1] if sharpen else None,
                       "name": s.get("name"), "_index": i})
    blocks.sort(key=lambda b: (b["start"], b["end"]))
    out, cursor = [], 0
    for b in blocks:
        if b["start"] < cursor:
            dropped.append({"index": b["_index"], "reason": "overlaps an earlier block (the earlier one is kept)"})
            continue
        out.append(b)
        cursor = b["end"]
    for b in out:
        b.pop("_index", None)
    total = n_layers + sum((b["end"] - b["start"]) * (b["repeats"] - 1) for b in out)
    cap = max(n_layers, min(n_layers * 4, 512))
    if total > cap:
        raise LoopError(f"loop schedule has {total} layer visits, above the cap of {cap} for a {n_layers}-layer model")
    return out, dropped


def expand_schedule(blocks, n_layers):
    """Flat list of physical layer indices in visit order (for reports and tests)."""
    sched, cursor = [], 0
    for b in blocks:
        sched.extend(range(cursor, b["start"]))
        for _ in range(b["repeats"]):
            sched.extend(range(b["start"], b["end"]))
        cursor = b["end"]
    sched.extend(range(cursor, n_layers))
    return sched


def plan_key(b):
    return (b["start"], b["end"], b["mhc_beta"], b["mhc_mode"], b["sharpen_eps"], b["sharpen_gain"])


def sharpen_delta(delta, eps, gain):
    """RMS-preserving signed power sharpening (mlxcel ``sharpen_and_scale_delta``).  Half-precision activations
    are computed in float32 and cast back, as mlxcel does."""
    d = delta.float() if delta.dtype in (torch.bfloat16, torch.float16) else delta
    if abs(eps) <= _EPS:
        out = d if abs(gain - 1.0) <= _EPS else d * gain
    else:
        p = min(max(1.0 + eps, 0.05), 5.0)
        rms_o = torch.sqrt(d.square().mean(-1, keepdim=True) + 1e-12)
        u = torch.sign(d) * torch.pow(d.abs() + 1e-6, p)
        rms_u = torch.sqrt(u.square().mean(-1, keepdim=True) + 1e-12)
        out = u * ((rms_o / rms_u) * gain)
    return out.to(delta.dtype)


def mix_weights(beta, like):
    """(1 - beta, beta) as scalars of the activation dtype.  mlxcel forms both in float32 first."""
    b = np.float32(beta)
    # made on the device (no host -> device copy), so the loop can be recorded into a CUDA graph
    wa = torch.full((), float(np.float32(1.0) - b), dtype=torch.float32, device=like.device).to(like.dtype)
    wr = torch.full((), float(b), dtype=torch.float32, device=like.device).to(like.dtype)
    return wa, wr


# ------------------------------------------------------------------ plans ----

class Plan:
    """One distinct loop block and the per-visit KV caches of its repeat passes."""
    __slots__ = ("key", "start", "end", "beta", "mode", "sharpen", "caches", "refs", "nbytes", "last_used", "passes")

    def __init__(self, b):
        self.key = plan_key(b)
        self.start, self.end = b["start"], b["end"]
        self.beta, self.mode = b["mhc_beta"], b["mhc_mode"]
        self.sharpen = (b["sharpen_eps"], b["sharpen_gain"]) if b["sharpen_eps"] is not None else None
        self.caches = {}           # (owner layer, pass index >= 1) -> engine cache handle
        self.refs = 0
        self.nbytes = 0
        self.passes = 1            # caches exist for passes 1 .. passes-1
        self.last_used = time.time()

    def describe(self):
        return {"start": self.start, "end": self.end, "mhc_beta": self.beta, "mhc_mode": self.mode,
                "sharpen": self.sharpen, "passes_cached": self.passes, "cache_bytes": self.nbytes, "refs": self.refs}


class ReqLoop:
    """A loop attached to one request."""
    __slots__ = ("plan", "repeats", "dynamic", "name", "forced")

    def __init__(self, plan, repeats, dynamic=False, name=None):
        self.plan, self.repeats, self.dynamic, self.name = plan, repeats, dynamic, name
        self.forced = None         # live control: a fixed commit count for a dynamic loop


class _PlanPass:
    __slots__ = ("plan", "run", "commit", "rmax", "entry", "same")

    def __init__(self, plan):
        self.plan = plan
        self.run = {}              # batch index -> number of passes that are computed for this row
        self.commit = {}           # batch index -> number of passes whose result is used (1 = not looped)
        self.rmax = 1
        self.entry = None
        self.same = []             # [(batch index, ReqLoop)] rows whose commit is decided at the block end


class LoopPass:
    """State of one engine forward pass that contains at least one looping request."""

    def __init__(self, n_tok, n_req, device):
        self.T, self.R, self.device = n_tok, n_req, device
        self.spans = {}            # batch index -> (first token row, end)
        self.pps = {}              # plan key -> _PlanPass
        self.by_end, self.by_start = {}, {}
        self.ver = {}              # owner layer -> {batch index: cache handle}  (rows absent = engine's own cache)
        self.args = {}
        self.capture = set()
        self.next_base = 0
        self.order_ok = True
        self.replaying = False
        self.dirty = False
        self.live = None           # float [R]: rows whose activations count for monitors in the current layer call
        self.masks = {}
        self.pending_multi = {}
        self.bound = {}
        self.adaptive = []         # batch indices waiting for the prefill-time adaptive decision
        self.x0 = None
        self.all_rows = False      # self-test: every row loops, no masks
        self.calls = 0

    def mask(self, bs):
        """bool [T, 1] selecting the token rows of the given batch indices; None = every row."""
        if self.all_rows or bs is None:
            return None
        key = frozenset(bs)
        m = self.masks.get(key)
        if m is None:
            m = torch.zeros((self.T, 1), dtype=torch.bool, device=self.device)
            for b in key:
                a, e = self.spans[b]
                m[a:e] = True
            self.masks[key] = m
        return m

    def live_vec(self, bs):
        v = torch.zeros((max(self.R, 1),), dtype=torch.float32, device=self.device)
        if self.all_rows:
            v += 1.0
        elif bs:
            if len(bs) == self.R:
                v.fill_(1.0)
            else:
                for b in sorted(bs):       # fills on the device (no host -> device copy: CUDA-graph safe)
                    v[b] = 1.0
        return v


class LoopEngine:
    """Owns the layer hooks, the per-visit caches and the per-pass loop execution."""

    def __init__(self, core):
        self.core = core
        self.adapter = None
        self.layers = []
        self.n = 0
        self.lp = None
        self.plans = {}
        self.cache_bytes = 0
        self.budget = int(float(os.environ.get("LIVECTL_LOOP_CACHE_GB", "12")) * (1 << 30))
        # Test-only switch: make every visit share the engine's own KV cache (the naive port).  It reproduces the
        # prefill/decode mismatch that per-visit caches fix; never use it for results.
        self.shared_kv = os.environ.get("LIVECTL_UNSAFE_LOOP_SHARED_KV") == "1"
        self.counters = {"loop_passes": 0, "replay_calls": 0, "multi_version_calls": 0, "plans_allocated": 0,
                         "plans_freed": 0, "adaptive_fired": 0, "order_violations": 0}
        self.trace_layers = None    # self-test: list of base layer indices seen

    # ---------------------------------------------------------------- setup ----

    def attach(self, adapter):
        self.adapter = adapter
        self.layers = list(adapter.layers)
        self.n = len(self.layers)
        for i, m in enumerate(self.layers):
            m.register_forward_pre_hook(self._make_pre(i), with_kwargs=True)
            m.register_forward_hook(self._make_post(i), with_kwargs=True)

    def _make_pre(self, i):
        def pre(mod, args, kwargs):
            return self._pre(i, args, kwargs)
        return pre

    def _make_post(self, i):
        def post(mod, args, kwargs, out):
            return self._post(i, args, kwargs, out)
        return post

    # ---------------------------------------------------------------- plans ----

    def acquire(self, block, repeats=None):
        """Get (allocating if needed) the plan for a normalised block, with caches for `repeats` passes."""
        if self.adapter is None:
            raise LoopError("layer looping is not available: no decoder layers were found on this model")
        repeats = repeats or block["repeats"]
        key = plan_key(block)
        plan = self.plans.get(key)
        if plan is None:
            plan = Plan(block)
        if repeats > plan.passes and not self.shared_kv:
            owners = [l for l in range(plan.start, plan.end) if self.adapter.owner(l) == l]
            need = sum(self.adapter.cache_bytes(l) for l in owners) * (repeats - plan.passes)
            self._make_room(need, keep=plan)
            done = []
            try:
                for p in range(plan.passes, repeats):
                    for l in owners:
                        # an adapter whose visit handles name a pass (SGLang sub-batch) is told which one
                        plan.caches[(l, p)] = self.adapter.alloc(l, p) if getattr(
                            self.adapter, "alloc_takes_pass", False) else self.adapter.alloc(l)
                        done.append((l, p))
            except Exception as e:      # typically CUDA out of memory
                for k in done:
                    self.adapter.free(plan.caches.pop(k))
                raise LoopError(f"could not allocate per-visit KV caches for loop [{plan.start},{plan.end}): "
                                f"{type(e).__name__}: {e}")
            plan.nbytes += need
            self.cache_bytes += need
            self.counters["plans_allocated"] += 1
        plan.passes = max(plan.passes, repeats)
        self.plans[key] = plan
        plan.refs += 1
        plan.last_used = time.time()
        return plan

    def release(self, plan):
        plan.refs = max(0, plan.refs - 1)
        plan.last_used = time.time()

    def _make_room(self, need, keep=None):
        if self.cache_bytes + need <= self.budget:
            return
        for p in sorted((p for p in self.plans.values() if p.refs == 0 and p is not keep), key=lambda p: p.last_used):
            self._free(p)
            if self.cache_bytes + need <= self.budget:
                return
        raise LoopError(f"per-visit KV caches would need {(self.cache_bytes + need) / 2**30:.2f} GiB, above the "
                        f"budget of {self.budget / 2**30:.2f} GiB (LIVECTL_LOOP_CACHE_GB); unregister loop profiles "
                        f"or start the engine with a smaller KV cache")

    def _free(self, plan):
        for h in plan.caches.values():
            self.adapter.free(h)
        plan.caches.clear()
        self.cache_bytes -= plan.nbytes
        plan.nbytes, plan.passes = 0, 1
        self.plans.pop(plan.key, None)
        self.counters["plans_freed"] += 1

    def gc(self):
        """Free every plan nobody references (called when profiles are removed)."""
        for p in [p for p in self.plans.values() if p.refs == 0]:
            self._free(p)

    def status(self):
        per_layer = None
        try:
            if self.adapter is not None and self.plans:
                per_layer = {str(l): self.adapter.cache_bytes(l) for l in range(self.n) if self.adapter.owner(l) == l}
        except Exception:
            per_layer = None
        return {"layers": self.n, "kv_bytes_per_layer_visit": per_layer, "plans": [p.describe() for p in self.plans.values()],
                "cache_bytes": self.cache_bytes, "budget_bytes": self.budget, "counters": dict(self.counters),
                "shared_kv_unsafe": self.shared_kv}

    # ------------------------------------------------------------ pass state ----

    def begin(self, lp):
        self.lp = lp
        if lp is not None:
            self.counters["loop_passes"] += 1

    def add_row(self, lp, b, span, loops, commit):
        """Register one looping request of this pass.  commit: {id(ReqLoop): passes to use}."""
        lp.spans[b] = span
        for rl in loops:
            pp = lp.pps.get(rl.plan.key)
            if pp is None:
                pp = lp.pps[rl.plan.key] = _PlanPass(rl.plan)
                lp.by_end.setdefault(rl.plan.end, []).append(pp)
                if rl.plan.sharpen is not None and rl.plan.start > 0:
                    lp.by_start.setdefault(rl.plan.start, []).append(pp)
            pp.run[b] = rl.repeats
            pp.commit[b] = commit.get(id(rl), rl.repeats if not rl.dynamic else 1)
            pp.rmax = max(pp.rmax, rl.repeats)
            lp.capture.update(range(rl.plan.start, rl.plan.end))

    def end(self):
        """Close the pass.  Returns None when all base layers were seen once and in order, else a message."""
        lp, self.lp = self.lp, None
        if lp is None:
            return None
        for L, h in list(lp.bound.items()):
            self.adapter.bind(L, None)
        if not lp.order_ok or lp.next_base != self.n:
            self.counters["order_violations"] += 1
            return (f"livectl: decoder-layer hooks did not fire in order (saw {lp.next_base} of {self.n} layers); "
                    f"the engine is running a compiled/CUDA-graph or fused layer-stack path, where a per-request "
                    f"layer schedule cannot be applied")
        return None

    # ----------------------------------------------------------------- hooks ----

    def _pre(self, L, args, kwargs):
        if self.trace_layers is not None and (self.lp is None or not self.lp.replaying):
            self.trace_layers.append(L)
        lp = self.lp
        if lp is None or lp.replaying:
            return None
        if L != lp.next_base:
            lp.order_ok = False
        lp.next_base = L + 1
        ad = self.adapter
        if L in lp.capture or lp.adaptive:
            lp.args[L] = (args, kwargs)
        if lp.adaptive and L == 0:
            lp.x0 = ad.keep(ad.get_h(args, kwargs))
        for pp in lp.by_start.get(L, ()):
            pp.entry = ad.keep(ad.get_h(args, kwargs))
        owner = ad.owner(L)
        if owner != L and not self.shared_kv:
            groups = self._ver_groups(lp, owner, None)
            if len(groups) > 1:
                lp.args[L] = (args, kwargs)
                lp.pending_multi[L] = (groups, ad.keep(ad.get_h(args, kwargs)))
                lp.live = lp.live_vec(groups[0][1])
            if groups[0][0] is not None:
                ad.bind(L, groups[0][0])
                lp.bound[L] = True
        return None

    def _post(self, L, args, kwargs, out):
        lp = self.lp
        if lp is None or lp.replaying:
            return None
        ad = self.adapter
        h = ad.out_h(out)
        multi = lp.pending_multi.pop(L, None)
        if multi is not None:
            groups, x_in = multi
            for handle, bs in groups[1:]:
                lp.live = lp.live_vec(bs)
                ad.bind(L, handle)
                o = self._call(lp, L, x_in, consume=False)
                h = torch.where(lp.mask(bs), o, h)
                self.counters["multi_version_calls"] += 1
            lp.live = None
        if lp.bound.pop(L, None) or multi is not None:
            ad.bind(L, None)
        for pp in lp.by_end.get(L + 1, ()):
            h = self._run_block(lp, pp, h)
        if L == self.n - 1 and lp.adaptive:
            h = self._adaptive(lp, h)
        if lp.dirty:
            lp.dirty = False
            return ad.wrap_out(out, h, kwargs)
        return None

    # ------------------------------------------------------------- execution ----

    def _call(self, lp, L, x, consume):
        lp.replaying = True
        try:
            a, kw = lp.args[L]
            o = self.adapter.call(self.layers[L], a, kw, x, consume)
        finally:
            lp.replaying = False
        lp.dirty = True
        lp.calls += 1
        self.counters["replay_calls"] += 1
        return o

    def _ver_groups(self, lp, owner, rows):
        """Partition rows by which copy of `owner`'s KV cache they must read: [(handle or None, rows or None)]."""
        d = lp.ver.get(owner)
        if not d:
            return [(None, None)]
        by = {}
        for b in (rows if rows is not None else range(lp.R)):
            hd = d.get(b)
            by.setdefault(id(hd) if hd is not None else None, [hd, []])[1].append(b)
        if len(by) == 1:
            hd, _ = next(iter(by.values()))
            return [(hd, None)]
        out = [(by[None][0], by[None][1])] if None in by else []
        out += [(v[0], v[1]) for k, v in by.items() if k is not None]
        return out

    def _exec(self, lp, L, x, consume, plan=None, p=0, rows=None, live=None):
        """Run layer L on x during a replay, with the right KV cache bound.  plan/p: inside a repeat pass."""
        ad = self.adapter
        owner = ad.owner(L)
        if self.shared_kv:
            return self._call(lp, L, x, consume)
        if owner == L or (plan is not None and plan.start <= owner < plan.end):
            handle = plan.caches[(owner, p)] if plan is not None else None
            ad.bind(L, handle)
            try:
                return self._call(lp, L, x, consume)
            finally:
                ad.bind(L, None)
        groups = self._ver_groups(lp, owner, rows)
        out = None
        try:
            for handle, bs in groups:
                ad.bind(L, handle)
                if len(groups) > 1:
                    lv = lp.live_vec(bs)
                    lp.live = lv if live is None else lv * live
                    self.counters["multi_version_calls"] += 1
                o = self._call(lp, L, x, consume and len(groups) == 1)
                out = o if out is None else torch.where(lp.mask(bs), o, out)
        finally:
            ad.bind(L, None)
            lp.live = live
        return out

    def _run_block(self, lp, pp, h):
        """h: hidden state after the engine's own (first) pass through the block.  Returns the merged result."""
        plan, ad = pp.plan, self.adapter
        if pp.same:
            self.core._loop_decide_same(lp, pp)
        rows = sorted(pp.run)
        result = h
        cur = h
        if plan.sharpen is not None:
            eps, gain = plan.sharpen
            cur = (pp.entry + sharpen_delta(h - pp.entry, eps, gain)) if pp.entry is not None \
                else sharpen_delta(h, eps, gain)
            # single-pass sharpening (static loop with repeats == 1): the sharpened state is the block output.
            # Dynamic loops always have run >= 2, so their un-looped rows keep the untouched model output.
            first = [b for b in rows if pp.commit[b] == 1 and pp.run[b] == 1]
            if first:
                m = lp.mask(first if len(first) < lp.R else None)
                result = cur if m is None else torch.where(m, cur, result)
                lp.dirty = True
        anchor = None
        if plan.beta is not None and pp.rmax > 1:
            anchor = ad.keep(cur)
            wa, wr = mix_weights(plan.beta, h)
        x = cur
        for p in range(1, pp.rmax):
            run = [b for b in rows if pp.run[b] > p]
            if not run and not lp.all_rows:
                break
            live_rows = [b for b in rows if pp.commit[b] > p]
            live = lp.live_vec(live_rows)
            lp.live = live
            for l in range(plan.start, plan.end):
                x = self._exec(lp, l, x, consume=(l != plan.start), plan=plan, p=p, rows=run, live=live)
            lp.live = None
            if anchor is not None:
                mixed = anchor * wa + x * wr
                if p + 1 < pp.rmax and plan.mode == "birkhoff":
                    anchor = anchor * wr + x * wa
                x = mixed
            done = [b for b in rows if pp.commit[b] == p + 1]
            if lp.all_rows:
                result = x
            elif done:
                m = lp.mask(done if len(done) < lp.R else None)
                result = x if m is None else torch.where(m, x, result)
            if not self.shared_kv:
                for l in range(plan.start, plan.end):
                    if ad.owner(l) == l:
                        d = lp.ver.setdefault(l, {})
                        hd = plan.caches[(l, p)]
                        for b in (range(lp.R) if lp.all_rows else live_rows):
                            d[b] = hd
        return result

    def _adaptive(self, lp, h_final):
        """Prefill-time adaptive loops (mlxcel `adaptive_loops`): decide from the monitor scores of the pass that
        just ended; if a rule fires, run the whole layer stack again with the loop active (mlxcel re-prefills)."""
        fired = self.core._loop_decide_adaptive(lp)      # {batch index: [ReqLoop]}
        lp.adaptive = []
        if not fired:
            return h_final
        self.counters["adaptive_fired"] += len(fired)
        ad = self.adapter
        # rebuild the loop plan of this pass for the fired rows
        lp.pps, lp.by_end, lp.by_start, lp.ver = {}, {}, {}, {}
        for b, loops in fired.items():
            self.add_row(lp, b, lp.spans[b], loops, {})
        bs = sorted(fired)
        live = lp.live_vec(bs)
        x = lp.x0
        for L in range(self.n):
            for pp in lp.by_start.get(L, ()):
                pp.entry = ad.keep(x)
            lp.live = live
            x = self._exec(lp, L, x, consume=(L != 0), rows=None, live=live)
            lp.live = None
            for pp in lp.by_end.get(L + 1, ()):
                x = self._run_block(lp, pp, x)
        m = lp.mask(bs if len(bs) < lp.R else None)
        return x if m is None else torch.where(m, x, h_final)

