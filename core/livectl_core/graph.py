# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
livectl_core.graph -- probing and steering that survive torch.compile and CUDA graphs.

In their default (serving) configuration both engines record the forward pass once and replay it: vLLM compiles
the model with torch.compile and captures CUDA graphs, SGLang captures CUDA graphs.  Python code inside the
forward pass -- such as the hooks of `core.Core` -- runs while recording and never again.

`GraphCore` therefore does its work with tensor operations that become part of the recording.  A small function
is hooked onto every probe site *before* the engine records anything.  It only reads and writes buffers of a
fixed size and address:

    read    idx     which token row is the last token of request slot j; which slot a token row belongs to
            W       per slot: coefficient of every vector in the vector bank
            Q       per slot: thresholds / gains of conditional steering and of same-token rules
            B       per site: the bank of steering directions       (replaced when profiles are registered)
            cD ...  per site: probe directions of conditional steering
            kD ...  per decision site: probe directions of same-token rules
    write   stash   per site: the branch output at the last token of every slot (before steering)
            zc      per site: probe values used by conditional steering
            kout    per decision site: which same-token rules fired
            tick    a counter, so the host can tell that the recorded operations really ran

Per forward pass the host only changes buffer *contents* (`begin_pass`), reads the outputs back and computes the
probe values of every request from the stash (`end_pass`), then puts the buffers back to their neutral state.
Nothing on this path makes the host wait for the device except the read-back itself, so the engine keeps
overlapping its own CPU work with the forward pass.  How long the read-back may stay pending depends on who needs
the numbers:

    the current step's sampling   (a block monitor or rule, a stop, a capture, a request's first pass)
                                  -> evaluated right after the forward pass (the host waits for it)
    the next step's coefficients  (the profile has rules)
                                  -> evaluated at the start of the next pass
    only the record               (flag monitors, vectors, conditional steering)
                                  -> evaluated whenever the numbers have arrived, at the latest on the next
                                     control call or when the request ends

LIVECTL_GRAPH_SYNC=1 evaluates every pass right away.
Registering or replacing a profile rewrites rows of the banks -- nothing is recorded again.  In the neutral state
the recorded operations add exact zeros, so a pass that livectl does not bracket (warm-up, other requests) is not
changed.

What the recording contains is fixed at start-up (`GraphConfig`, environment variables):

    LIVECTL_GRAPH_LEVEL    probe  read only                                  (flag / block monitors, next-token
                                                                              block / flag rules, captures)
                           steer  + vector steering and same-token rules     (vectors, add / remove rules,
                                                                              live control)            [default]
                           full   + conditional steering decided per site    (monitor action "steer")
    LIVECTL_GRAPH_STEER_SITES  sites that can be steered (default: all), e.g. "10-30"
    LIVECTL_GRAPH_COND_SITES   sites with conditional steering at level full (default: the steer sites)
    LIVECTL_GRAPH_ROWS     request slots per forward pass that can carry a profile          (default 64)
    LIVECTL_GRAPH_VECTORS  size of the vector bank                                          (default 8)
    LIVECTL_GRAPH_COND     size of the conditional-steering bank (level full)               (default 4)
    LIVECTL_GRAPH_SAME     number of same-token rule slots                                  (default 4)
    LIVECTL_GRAPH_DECIDE   sites where a same-token rule may decide: "every4" (the attention site of every
                           4th layer, default), "none", or a site list such as "20.attn,24.attn"

A feature that the recording does not contain is refused with an error when the profile is registered or the
request arrives -- never silently ignored, and never by switching the engine to eager execution.  Layer loops
need Python between the layers and are not available in this mode at all.

Two variants of the recorded hook exist, with the same arithmetic: `_graph_site` for engines that trace the model
with torch.compile (vLLM), `_capture_site` for engines that execute the hook while capturing CUDA graphs (SGLang).
"""
import json
import os
import time

import numpy as np
import torch

from .core import CAPTURE_STEPS_MAX, K_LOOPS, K_PROFILE, Core, SelfTestError, UNFUSED, _Batch, _expand_sites, _Group, set_unfused
from .loops import LoopError

LEVELS = ("off", "probe", "steer", "full")
MAX_PENDING = 8          # passes whose read-back may be queued at once


class GraphUnsupported(ValueError):
    """A profile or request needs something the recorded graph does not contain."""


def _env_int(name, default, lo, hi):
    try:
        v = int(os.environ.get(name, default))
    except ValueError:
        raise ValueError(f"livectl: {name} must be an integer")
    if not lo <= v <= hi:
        raise ValueError(f"livectl: {name} must be between {lo} and {hi}")
    return v


class GraphConfig:
    def __init__(self, level="steer", rows=64, vectors=8, cond=4, same=4, decide="every4", max_tokens=8192,
                 steer_sites="all", cond_sites="all", compiled=False):
        if level not in LEVELS:
            raise ValueError(f"livectl: LIVECTL_GRAPH_LEVEL must be one of {LEVELS}")
        self.level, self.rows, self.max_tokens = level, int(rows), int(max_tokens)
        self.steer = level in ("steer", "full")
        self.inline = level == "full"
        self.vectors = int(vectors) if self.steer else 0
        self.cond = int(cond) if self.inline else 0
        self.same = int(same) if self.steer else 0
        self.decide = decide if (self.steer and self.same) else "none"
        self.steer_sites = steer_sites if self.steer else "none"
        self.cond_sites = cond_sites if self.inline else "none"
        # compiled: the engine traces the hook with torch.compile (which fuses the operations itself); otherwise
        # every operation is one kernel of the captured graph and writing results directly with out= saves some
        self.compiled = bool(compiled)

    @classmethod
    def from_env(cls, max_tokens, compiled=False):
        return cls(level=os.environ.get("LIVECTL_GRAPH_LEVEL", "steer").lower(),
                   steer_sites=os.environ.get("LIVECTL_GRAPH_STEER_SITES", "all"),
                   cond_sites=os.environ.get("LIVECTL_GRAPH_COND_SITES", "all"),
                   compiled=compiled,
                   rows=_env_int("LIVECTL_GRAPH_ROWS", 64, 1, 4096),
                   vectors=_env_int("LIVECTL_GRAPH_VECTORS", 8, 1, 64),
                   cond=_env_int("LIVECTL_GRAPH_COND", 4, 1, 64),
                   same=_env_int("LIVECTL_GRAPH_SAME", 4, 0, 32),
                   decide=os.environ.get("LIVECTL_GRAPH_DECIDE", "every4"),
                   max_tokens=max_tokens)

    def describe(self):
        return {"level": self.level, "rows": self.rows, "vectors": self.vectors, "cond": self.cond,
                "same": self.same, "decide": self.decide, "steer_sites": self.steer_sites,
                "cond_sites": self.cond_sites, "max_tokens": self.max_tokens}

    def marker(self):
        """Identifies what the recording contains (part of the engine's compile-cache key)."""
        return "livectl-graph:" + json.dumps(dict(self.describe(), hook=2), sort_keys=True)


# True while the eager sub-batch runs (graph.py docstring, "Sub-batch").  The recorded hooks then do nothing: the
# sub-batch is computed by the eager controller's own hooks.  Read at trace time as False, i.e. it adds nothing to
# the recording.
SUB_ACTIVE = [False]


# ------------------------------------------------------------------ the recorded part ----

def _graph_site(mod, inp, out):
    """Forward hook of a probe site, the variant for engines that trace the model with torch.compile.

    Everything here is a tensor operation on fixed-size buffers, so it has the same effect when executed eagerly,
    traced by torch.compile, or replayed from a CUDA graph.  The Python branches depend only on constants set at
    install time.  Buffers are separate tensors that are only read or overwritten as a whole (the compiler keeps
    such writes as they are); the compiler fuses the small operations into the surrounding kernels."""
    if SUB_ACTIVE[0]:
        return None
    is_tuple = isinstance(out, (tuple, list))
    o = out[0] if is_tuple else out
    if o.dim() != 2:
        return None
    rc1 = mod.lc_rc1
    if mod.lc_is_first:
        mod.lc_tick0.add_(1)
    idx = mod.lc_idx
    L = o.index_select(0, idx[:rc1])                    # [slots + 1, H]: last-token row of every slot
    mod.lc_stash.copy_(L)
    new = None
    if mod.lc_is_decide:
        # same-token rules: mean probe value over the sites seen so far -> raise coefficients from this site on
        Lp = torch.stack([m.lc_stash for m in mod.lc_prev] + [L], 0)           # [sites so far, slots + 1, H]
        z = (torch.bmm(Lp, mod.lc_kDt).float() - mod.lc_kpn) / mod.lc_kspan    # [sites so far, slots + 1, rules]
        pm = z.sum(0) / mod.lc_kcnt
        Q = mod.lc_Q
        k0, k1, k2, k3 = mod.lc_kcols
        fire = torch.where(pm * Q[:, k0:k1] >= Q[:, k1:k2], Q[:, k2:k3], 0.0)  # signed scale where the rule fires
        mod.lc_kout.copy_(fire)
        mod.lc_W.add_(fire @ mod.lc_kmap)
    if mod.lc_is_steer and o.shape[0] <= mod.lc_tmax:   # a larger pass is left alone (its requests are failed)
        Wt = mod.lc_W                                   # [slots + 1, vectors]; the last row is all zero
        if mod.lc_is_inline:
            # conditional steering: where this site's own probe value reaches the request's threshold
            z = ((L @ mod.lc_cDt).float() - mod.lc_cpn) / mod.lc_cspan         # [slots + 1, cond]
            mod.lc_zc.copy_(z)
            Q = mod.lc_Q
            c0, c1, c2 = mod.lc_ccols
            Wt = torch.cat([Wt, torch.where(z >= Q[:, c0:c1], Q[:, c1:c2], 0.0)], 1)
        add = (Wt @ mod.lc_B).to(o.dtype)               # [slots + 1, H]
        new = o + add.index_select(0, idx[rc1:rc1 + o.shape[0]])
    if mod.lc_is_last:
        mod.lc_tick1.add_(1)
    if new is None:
        return None
    return (new,) + tuple(out[1:]) if is_tuple else new


def _capture_site(mod, inp, out):
    """Forward hook of a probe site, the variant for engines that execute the hook while capturing a CUDA graph
    (no compiler).  The same arithmetic as `_graph_site`, arranged for few kernels, since every operation is one
    kernel of the captured graph: results are written straight into the buffers (out=), the per-site buffers are
    slices of contiguous ones, and the vector part of the steering sum is computed for a whole run of sites at
    once.  Coefficients only change at decision sites (same-token rules), so the runs are: the steered sites
    before the first decision site, then from each decision site up to the next one."""
    if SUB_ACTIVE[0]:
        return None
    is_tuple = isinstance(out, (tuple, list))
    o = out[0] if is_tuple else out
    if o.dim() != 2:
        return None
    rc1 = mod.lc_rc1
    if mod.lc_is_first:
        mod.lc_tick0.add_(1)
    idx = mod.lc_idx
    L = torch.index_select(o, 0, idx[:rc1], out=mod.lc_stash)                  # [slots + 1, H]
    fits = o.shape[0] <= mod.lc_tmax                    # a larger pass is left alone (its requests are failed)
    if mod.lc_is_seg_start and not mod.lc_is_decide and fits:
        mod.lc_add_seg.copy_(torch.matmul(mod.lc_W, mod.lc_Bv_seg))            # [sites of the run, slots + 1, H]
    if mod.lc_is_decide:
        z = (torch.bmm(mod.lc_stash_upto, mod.lc_kDt).float() - mod.lc_kpn) / mod.lc_kspan
        pm = z.sum(0) / mod.lc_kcnt
        Q = mod.lc_Q
        k0, k1, k2, k3 = mod.lc_kcols
        fire = torch.where(pm * Q[:, k0:k1] >= Q[:, k1:k2], Q[:, k2:k3], mod.lc_zero, out=mod.lc_kout)
        mod.lc_W.add_(fire @ mod.lc_kmap)
        if fits:
            mod.lc_add_seg.copy_(torch.matmul(mod.lc_W, mod.lc_Bv_seg))        # this site up to the next decision
    new = None
    if mod.lc_is_steer and fits:
        add = mod.lc_add                                # [slots + 1, H], activation dtype; last row all zero
        if mod.lc_is_inline:
            z = torch.div((L @ mod.lc_cDt).float() - mod.lc_cpn, mod.lc_cspan, out=mod.lc_zc)
            Q = mod.lc_Q
            c0, c1, c2 = mod.lc_ccols
            add = add + (torch.where(z >= Q[:, c0:c1], Q[:, c1:c2], 0.0) @ mod.lc_Bc).to(o.dtype)
        new = o + add.index_select(0, idx[rc1:rc1 + o.shape[0]])
    if mod.lc_is_last:
        mod.lc_tick1.add_(1)
    if new is None:
        return None
    return (new,) + tuple(out[1:]) if is_tuple else new


class _Bank:
    """Slots of a bank, shared by profiles with the same content and reused when nobody refers to them."""

    def __init__(self, n, what, env):
        self.n, self.what, self.env = n, what, env
        self.keys = [None] * n
        self.refs = [0] * n
        self.index = {}

    def acquire(self, key, fill):
        slot = self.index.get(key)
        if slot is None:
            slot = next((i for i in range(self.n) if self.keys[i] is None), None)
            if slot is None:
                slot = next((i for i in range(self.n) if self.refs[i] == 0), None)
            if slot is None:
                raise GraphUnsupported(
                    f"graph mode: all {self.n} {self.what} slots are in use by registered profiles or running "
                    f"requests (start the server with a larger {self.env}, or remove profiles)")
            if self.keys[slot] is not None:
                self.index.pop(self.keys[slot], None)
            fill(slot)
            self.keys[slot] = key
            self.index[key] = slot
        self.refs[slot] += 1
        return slot

    def release(self, slot):
        self.refs[slot] -= 1

    def used(self):
        return sum(1 for r in self.refs if r > 0)


class GraphSites:
    """The buffers, and the hooks that use them."""

    def __init__(self, cfg, sites, mods, device, dtype, hidden):
        self.cfg, self.sites, self.mods = cfg, sites, mods
        self.device, self.dtype, self.H = device, dtype, hidden
        S, rc1, f32 = len(sites), cfg.rows + 1, torch.float32
        self.S, self.rc1 = S, rc1
        nv, nc, nk = cfg.vectors, cfg.cond, cfg.same
        z = lambda *shape, dt=f32: torch.zeros(*shape, device=device, dtype=dt)     # noqa: E731
        self.idx = z(rc1 + cfg.max_tokens, dt=torch.long)
        self.idx[rc1:] = cfg.rows
        # Host staging buffers.  On CUDA they are pinned and copied with non_blocking=True: an ordinary
        # host -> device copy waits for everything queued on the device (i.e. for the previous forward pass).
        self.cuda = device.type == "cuda"
        self.idx_host = self._host_buf(rc1 + cfg.max_tokens, torch.long)
        self.idx_np = self.idx_host.numpy()
        self.staged = None                 # CUDA event: the last staged copies have been consumed
        self.tick0, self.tick1 = z(1, dt=torch.long), z(1, dt=torch.long)
        self.zero = z(())
        if cfg.compiled:
            self.stash_all = None
            self.stash = [z(rc1, hidden, dt=dtype) for _ in range(S)]
        else:
            self.stash_all = z(S, rc1, hidden, dt=dtype)
            self.stash = [self.stash_all[i] for i in range(S)]
        self.W = z(rc1, max(nv, 1))
        self.W_host = self._host_buf((rc1, max(nv, 1)), f32)
        self.W_np = self.W_host.numpy()
        # Q columns: [cond threshold | cond gain | rule sign | rule value | rule scale]
        self.ccols = (0, nc, 2 * nc)
        self.kcols = (2 * nc, 2 * nc + nk, 2 * nc + 2 * nk, 2 * nc + 3 * nk)
        q0 = np.zeros((rc1, max(2 * nc + 3 * nk, 1)), dtype=np.float32)
        q0[:, 0:nc] = np.inf
        q0[:, self.kcols[0]:self.kcols[1]] = 1.0
        q0[:, self.kcols[1]:self.kcols[2]] = np.inf
        self.Q0_np = q0
        self.Q_host = self._host_buf(q0.shape, f32)
        self.Q_np = self.Q_host.numpy()
        self.Q_np[:] = q0
        self.q_host_dirty = False          # the staging copy of Q holds values of an earlier pass
        self.Q0 = torch.from_numpy(q0).to(device)
        self.Q = self.Q0.clone()
        self.steer_set = self._site_set(cfg.steer_sites, "LIVECTL_GRAPH_STEER_SITES") if cfg.steer else set()
        self.cond_set = (self._site_set(cfg.cond_sites, "LIVECTL_GRAPH_COND_SITES") & self.steer_set) \
            if cfg.inline else set()
        on, onc = self.steer_set, self.cond_set
        self.steer_list = sorted(on)
        self.steer_pos = {s_: k for k, s_ in enumerate(self.steer_list)}
        # a site outside a set gets no buffer and no operation of that kind
        if cfg.compiled:
            # one bank per site: rows [vectors | conditional]
            self.B = [z(nv + (nc if i in onc else 0), hidden) if i in on else None for i in range(S)]
            self.Bv = [None if b is None else b[:nv] for b in self.B]
            self.Bc = [self.B[i][nv:] if i in onc else None for i in range(S)]
        else:
            # vectors of all steered sites in one tensor (for the batched steering sum), conditional rows per site
            self.B = None
            self.Bv_all = z(max(len(on), 1), max(nv, 1), hidden)
            self.Bv = [self.Bv_all[self.steer_pos[i]] if i in on else None for i in range(S)]
            self.Bc = [z(nc, hidden) if i in onc else None for i in range(S)]
            self.add_all = z(max(len(on), 1), rc1, hidden, dt=dtype)
        self.cDt = [z(hidden, nc, dt=dtype) if i in onc else None for i in range(S)]
        self.cpn = [z(nc) if i in onc else None for i in range(S)]
        self.cspan = [torch.ones(nc, device=device, dtype=f32) if i in onc else None for i in range(S)]
        self.zc = [z(rc1, nc) if i in onc else None for i in range(S)]
        self.decide = self._decide_sites()
        self.kDt, self.kpn, self.kspan, self.kcnt, self.kmap, self.kout = {}, {}, {}, {}, {}, {}
        for d in self.decide:
            self.kDt[d] = z(d + 1, hidden, nk, dt=dtype)
            self.kpn[d] = z(d + 1, 1, nk)
            self.kspan[d] = torch.ones(d + 1, 1, nk, device=device, dtype=f32)
            self.kcnt[d] = torch.ones(nk, device=device, dtype=f32)
            self.kmap[d] = z(nk, max(nv, 1))
            self.kout[d] = z(rc1, nk)
        self.vbank = _Bank(nv, "vector", "LIVECTL_GRAPH_VECTORS")
        self.cbank = _Bank(nc, "conditional-steering", "LIVECTL_GRAPH_COND")
        self.kbank = _Bank(nk, "same-token rule", "LIVECTL_GRAPH_SAME")
        self._stack_cache = {}
        self.armed = None

    def _site_set(self, spec, env):
        if spec in ("all", "", None):
            return set(range(self.S))
        want = set(_expand_sites(spec, self.sites))
        out = {i for i, k in enumerate(self.sites) if k in want}
        if not out:
            raise ValueError(f"livectl: {env} selects no site")
        return out

    def _host_buf(self, shape, dtype):
        t = torch.zeros(shape, dtype=dtype)
        return t.pin_memory() if self.cuda else t

    def staging_ready(self):
        """Call before writing the staging buffers: the previous pass's copies must have left them."""
        if self.staged is not None:
            self.staged.synchronize()
            self.staged = None

    def _decide_sites(self):
        cfg = self.cfg
        if cfg.decide in ("none", "", None):
            return []
        if cfg.decide == "every4":
            return [i for i, (layer, br) in enumerate(self.sites)
                    if br == "attn" and layer > 0 and layer % 4 == 0 and i in self.steer_set]
        want = set(_expand_sites(cfg.decide, self.sites))
        out = [i for i, k in enumerate(self.sites) if k in want and i > 0]
        if not out:
            raise ValueError("livectl: LIVECTL_GRAPH_DECIDE selects no site")
        miss = [f"{self.sites[i][0]}.{self.sites[i][1]}" for i in out if i not in self.steer_set]
        if miss:
            raise ValueError(f"livectl: LIVECTL_GRAPH_DECIDE sites {miss} are not in LIVECTL_GRAPH_STEER_SITES "
                             f"(a same-token rule acts from its decision site on)")
        return out

    def install(self):
        """Attach the buffers to the site modules and register the hooks.  Must run before the engine records."""
        cfg = self.cfg
        dec = set(self.decide)
        for s, mod in enumerate(self.mods):
            buf = lambda name, t: mod.register_buffer(name, t, persistent=False)     # noqa: E731
            mod.lc_rc1, mod.lc_tmax = self.rc1, cfg.max_tokens
            mod.lc_is_first, mod.lc_is_last = s == 0, s == self.S - 1
            steer, inline = s in self.steer_set, s in self.cond_set
            mod.lc_is_steer, mod.lc_is_inline, mod.lc_is_decide = steer, inline, s in dec
            buf("lc_idx", self.idx)
            buf("lc_stash", self.stash[s])
            if s == 0:
                buf("lc_tick0", self.tick0)
            if s == self.S - 1:
                buf("lc_tick1", self.tick1)
            if steer or s in dec:
                buf("lc_W", self.W)
            if cfg.compiled:
                if steer:
                    buf("lc_B", self.B[s])
            else:
                # plain attributes: these are slices of the contiguous buffers
                k = self.steer_pos.get(s)
                # a run of steered sites starts at the first steered site and at every decision site
                mod.lc_is_seg_start = steer and (k == 0 or s in dec)
                if steer:
                    mod.lc_add = self.add_all[k]
                    if inline:
                        mod.lc_Bc = self.Bc[s]
                if mod.lc_is_seg_start:
                    nxt = min([self.steer_pos[d] for d in dec if d > s], default=len(self.steer_list))
                    mod.lc_add_seg, mod.lc_Bv_seg = self.add_all[k:nxt], self.Bv_all[k:nxt]
                if s in dec:
                    mod.lc_stash_upto = self.stash_all[:s + 1]
                    mod.lc_zero = self.zero
            if inline or s in dec:
                buf("lc_Q", self.Q)
            if inline:
                mod.lc_ccols = self.ccols
                buf("lc_cDt", self.cDt[s])
                buf("lc_cpn", self.cpn[s])
                buf("lc_cspan", self.cspan[s])
                buf("lc_zc", self.zc[s])
            if s in dec:
                mod.lc_kcols = self.kcols
                if cfg.compiled:
                    mod.lc_prev = [self.mods[i] for i in range(s)]  # plain list: not registered as sub-modules
                buf("lc_kDt", self.kDt[s])
                buf("lc_kpn", self.kpn[s])
                buf("lc_kspan", self.kspan[s])
                buf("lc_kcnt", self.kcnt[s])
                buf("lc_kmap", self.kmap[s])
                buf("lc_kout", self.kout[s])
            mod.register_forward_hook(_graph_site if cfg.compiled else _capture_site)

    # ---- per pass ----

    def arm(self, T, use_q):
        rc1, nb = self.rc1, self.cuda
        self.idx[:rc1 + T].copy_(self.idx_host[:rc1 + T], non_blocking=nb)
        if self.cfg.steer:
            self.W.copy_(self.W_host, non_blocking=nb)
        if use_q:
            self.Q.copy_(self.Q_host, non_blocking=nb)
        if nb:
            self.staged = torch.cuda.Event()
            self.staged.record()
        self.tick0.zero_()                 # the recorded pass must bring both back to >= 1
        self.tick1.zero_()
        self.armed = (T, use_q)
        self._stack_cache = {}

    def disarm(self):
        """Back to the neutral state: every slot reads token row 0, no token row belongs to a slot, all
        coefficients zero.  A forward pass in this state computes exactly what the model computes without livectl."""
        if self.armed is None:
            return
        T, use_q = self.armed
        self.armed = None
        self.idx[:self.rc1].zero_()        # a stale row index could point past the end of a smaller batch
        self.idx[self.rc1:self.rc1 + T].fill_(self.cfg.rows)
        if self.cfg.steer:
            self.W.zero_()
        if use_q:
            self.Q.copy_(self.Q0)
        self._stack_cache = {}

    def neutral(self):
        self.armed = None
        self.idx[:self.rc1] = 0
        self.idx[self.rc1:] = self.cfg.rows
        self.W.zero_()
        self.Q.copy_(self.Q0)

    def stack(self, key, site_list, bufs=None):
        t = self._stack_cache.get(key)
        if t is None:
            src = self.stash if bufs is None else bufs
            t = self._stack_cache[key] = torch.stack([src[s] for s in site_list], 0)
        return t

    def ticks(self):
        return int(self.tick0), int(self.tick1)


class GraphCore(Core):
    mode = "graph"

    def __init__(self, engine):
        super().__init__(engine)
        self.gs = None
        self.cfg = None
        self._tick_ok = True
        self._host = {}
        self._pend = []                    # passes whose read-back is queued but not yet evaluated, oldest first
        self._pend_n = {}                  # request key -> number of its passes in that queue
        self._pool = {}                    # free pinned host buffers by size
        self.allow_defer = os.environ.get("LIVECTL_GRAPH_SYNC") != "1"
        self._hold_lazy = False            # tests: treat "the numbers have arrived" as false
        self.counters.update({"graph_rows_refused": 0, "graph_deferred": 0})
        # host-side time per active pass (seconds, summed): writing the buffers; queueing the read-back and the
        # return to the neutral state; waiting for the numbers right after the pass ("wait": the step's sampling
        # depends on them) or at the start of the next pass ("wait_deferred"); the per-request decisions
        self.perf = {"passes": 0, "begin": 0.0, "queue": 0.0, "wait": 0.0, "wait_deferred": 0.0, "decide": 0.0}
        # sub-batch (layer loops): an eager controller for the requests that need one, attached after warm-up
        self.sub = None
        self.subrun = None
        self._sub_rows = None              # this step: {request key: (batch index, start, end, phase, prefix)}
        self._sub_ops = []                 # this step: [(logits rows, eager controller logit operations)]
        self._sub_forced = []              # this step: [(logits row, eos)] of sub-batch requests that failed early

    # ---------------------------------------------------------------- install ----

    def install(self, model, layer_adapter=None, max_tokens=8192, compiled=False):
        """Register the recorded-graph hooks.  `layer_adapter` is ignored: layer loops are not available.
        compiled: the engine traces the model with torch.compile (see GraphConfig)."""
        if self.installed:
            return self.info
        cfg = GraphConfig.from_env(max_tokens, compiled=compiled)
        # level `off` records nothing, so the engine's passes keep its own (fused) kernels; the sub-batch switches
        # the unfused path on for its own passes only (sub_run)
        UNFUSED["main"] = cfg.level != "off"
        keys, seen = self._find_sites(model)
        self.sites = keys
        self.site_index = {k: i for i, k in enumerate(keys)}
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype
        mods = [seen[k][1] for k in keys]
        hidden = self._hidden_size(model, mods[0])
        self.hidden = hidden
        self.cfg = cfg
        if self.cfg.level != "off":
            self.gs = GraphSites(self.cfg, keys, mods, p.device, p.dtype, hidden)
            self.gs.install()
        self.installed = True
        self.null_profile = self._build_profile({"name": "-"}, allow_empty=True)
        gs = self.gs
        self.info.update({"n_sites": len(keys), "n_layers": 0, "dtype": str(p.dtype), "device": str(p.device),
                          "model_class": type(model).__name__, "graph": dict(
                              self.cfg.describe(), n_steer_sites=len(gs.steer_set) if gs else 0,
                              n_cond_sites=len(gs.cond_set) if gs else 0, compiled=self.cfg.compiled,
                              decide_sites=[f"{keys[d][0]}.{keys[d][1]}" for d in gs.decide] if gs else [])})
        return self.info

    # ------------------------------------------------------------------ sub-batch ----

    def attach_sub(self, sub, subrun):
        """Attach the eager controller that serves sub-batch requests (layer loops, and at level `off` every
        profile).  `sub` is a Core installed on the same model with a layer adapter whose per-visit caches live
        in a pool of their own; `subrun` is the engine adapter that runs one step's sub-batches
        (`run(rows, groups) -> [(logits rows, logit operations)]`, `release(key)`).  The two controllers share
        the profile registry, the request table and the id maps, so registration, live control and traces work
        the same for both kinds of request."""
        sub.profiles = self.profiles
        sub.req, sub.by_id, sub.done, sub.pending_ctl, sub.refs = self.req, self.by_id, self.done, \
            self.pending_ctl, self.refs
        self.loop = sub.loop               # loop plans of profiles registered here are those of the sub-batch
        self.sub, self.subrun = sub, subrun
        self.info["sub_batch"] = {"layers": sub.loop.n, "pool": subrun.describe()}

    def _needs_sub(self, spec):
        return bool(self.cfg is not None and self.cfg.level == "off") or any(
            spec.get(k) for k in ("layer_loops", "dynamic_loops", "adaptive_loops")) or any(
            r.get("do") == "loop" for r in spec.get("rules") or [])

    def sub_begin(self, rows):
        """rows: [(key, batch index, start, end, phase, prefix)] of sub-batch requests in this step."""
        self._sub_rows = {r[0]: (r[1], r[2], r[3], r[4], r[5] if len(r) > 5 else 0) for r in rows} or None
        self._sub_ops, self._sub_forced = [], []

    def sub_run(self, ib, hidden_states, logit_row):
        """Run this step's sub-batches.  logit_row(batch index) -> row of the logits tensor of that request."""
        rows, self._sub_rows = self._sub_rows, None
        if not rows:
            return
        groups = {}
        for key in rows:
            rs = self.req.get(key)
            if rs is None or rs.failed is not None:
                if rs is not None:
                    self._sub_forced.append((logit_row(rows[key][0]), rs.eos))
                continue
            sched = tuple(sorted((rl.plan.key, rl.repeats, rl.dynamic) for rl in rs.loops)) + \
                (("adaptive",) if rs.adaptive_pending else ())
            groups.setdefault(sched, []).append(key)
        if not groups:
            return
        SUB_ACTIVE[0] = True
        set_unfused(True)
        try:
            res, failed = self.subrun.run(ib, hidden_states, rows, list(groups.values()))
        finally:
            set_unfused(UNFUSED["main"])
            SUB_ACTIVE[0] = False
        for key, msg in failed:
            rs = self.req.get(key)
            if rs is not None:
                self.sub._fail(rs, "livectl_loop_pool", msg)
                self._sub_forced.append((logit_row(rows[key][0]), rs.eos))
        for b_idx, ops in res:
            if ops is not None:
                self._sub_ops.append(([logit_row(int(b)) for b in b_idx], ops))
        # a request left without any loop (an adaptive loop that did not trigger, or a loop spec that is a no-op)
        # has nothing for the sub-batch to do: it continues in the recorded pass like any other request (its
        # later steps are not traced)
        for key in rows:
            rs = self.req.get(key)
            if rs is not None and rs.failed is None and self._may_leave_sub(rs):
                rs.sub_done = True
                self.subrun.release(key)
                self.counters["sub_left"] = self.counters.get("sub_left", 0) + 1

    @staticmethod
    def _may_leave_sub(rs):
        p = rs.prof
        if p is None or rs.loops or rs.adaptive_pending or p.dyn or p.n_vec or p.rules or rs.armed or rs.force \
                or rs.score or rs.capture_steps is not None or rs.stop:
            return False
        if not p.monitors:              # e.g. lc_loops that normalise to no loop at all
            return True
        # an adaptive loop that did not trigger; its monitors only flag
        return rs.adaptive is not None and all(m["action"] == "flag" for m in p.monitors)

    @property
    def has_logit_ops(self):
        return self._logit_ops is not None or bool(self._sub_ops) or bool(self._sub_forced)

    def apply_logits(self, logits):
        Core.apply_logits(self, logits)
        ops, self._sub_ops = self._sub_ops, []
        for rows, op in ops:
            idx = torch.tensor(rows, device=logits.device, dtype=torch.long)
            part = logits.index_select(0, idx)
            self.sub._logit_ops = op
            self.sub.apply_logits(part)
            logits.index_copy_(0, idx, part)
        forced, self._sub_forced = self._sub_forced, []
        if forced:
            idx = torch.tensor([r for r, _ in forced], device=logits.device, dtype=torch.long)
            eos = torch.tensor([e for _, e in forced], device=logits.device, dtype=torch.long)
            logits[idx] = float("-inf")
            logits[idx, eos] = 0.0

    def take_failed(self):
        f = super().take_failed()
        if self.sub is not None:
            f.update(self.sub.take_failed())
        return f

    def take_stops(self):
        f = super().take_stops()
        if self.sub is not None:
            f.update(self.sub.take_stops())
        return f

    @staticmethod
    def _hidden_size(model, site_mod):
        w = getattr(site_mod, "weight", None)
        if w is not None and w.dim() == 1:
            return int(w.shape[0])
        cfg = getattr(model, "config", None)
        for obj in (cfg, getattr(cfg, "text_config", None)):
            h = getattr(obj, "hidden_size", None)
            if h:
                return int(h)
        raise RuntimeError("livectl: could not determine the hidden size of the probe sites")

    # ---------------------------------------------------------------- profiles ----

    def _build_profile(self, spec, allow_empty=False):
        if self.cfg is not None and self._needs_sub(spec) and not (allow_empty and spec.get("name") == "-"):
            # served by the eager sub-batch: built as in eager mode, nothing is recorded for it
            if self.sub is None:
                raise GraphUnsupported("graph mode: layer loops are not ready yet (the sub-batch controller is "
                                       "attached after the engine's warm-up)")
            self._check_sub_spec(spec)
            p = super()._build_profile(spec, allow_empty=allow_empty)
            p.sub = True
            p.g_refs, p.g_users, p.g_dropped = [], 0, False
            return p
        p = super()._build_profile(spec, allow_empty=allow_empty)
        p.sub = False
        p.g_refs, p.g_users, p.g_dropped = [], 0, False
        try:
            self._graph_tables(p)
        except Exception:
            self._release_slots(p)
            raise
        return p

    def _graph_tables(self, p):
        gs, cfg = self.gs, self.cfg
        dev, dt, f32 = self.device, self.dtype, torch.float32
        H = self.hidden
        # -- probes: computed after the pass from the stash, with the profile's own directions
        p.g_site_list = sorted(p.per_site)
        p.g_site_key = tuple(p.g_site_list)
        p.g_Dt = p.g_pn = p.g_span = p.g_cnt = None
        if p.n_mon:
            Sp = len(p.g_site_list)
            D = np.zeros((Sp, p.n_mon, H), dtype=np.float32)
            pn = np.zeros((Sp, 1, p.n_mon), dtype=np.float32)
            span = np.ones((Sp, 1, p.n_mon), dtype=np.float32)
            cnt = np.zeros(p.n_mon, dtype=np.float32)
            for a, si in enumerate(p.g_site_list):
                for (mi, B, pn_, span_, _thr, _sb) in p.per_site[si]:
                    if len(B) != H:
                        raise ValueError(f"direction of monitor {p.monitors[mi]['name']} has {len(B)} dimensions, "
                                         f"the model has {H}")
                    D[a, mi], pn[a, 0, mi], span[a, 0, mi] = B, pn_, span_
                    cnt[mi] += 1
            p.g_Dt = torch.from_numpy(D).to(dev).to(dt).transpose(1, 2).contiguous()     # [Sp, H, M]
            p.g_pn, p.g_span = torch.from_numpy(pn).to(dev), torch.from_numpy(span).to(dev)
            p.g_cnt = torch.from_numpy(np.maximum(cnt, 1.0)).to(dev)
        mon_sites = [[si for si in p.g_site_list if any(e[0] == mi for e in p.per_site[si])]
                     for mi in range(p.n_mon)]
        # -- vectors
        p.g_vslot = []
        if p.n_vec and not cfg.steer:
            raise GraphUnsupported("graph mode: this server records probes only (LIVECTL_GRAPH_LEVEL=probe); "
                                   "vectors need LIVECTL_GRAPH_LEVEL=steer or full")
        for vi in range(p.n_vec):
            rows = p.vec_rows[vi]
            off = sorted(set(rows) - gs.steer_set)
            if off:
                raise GraphUnsupported(
                    f"graph mode: vector {p.vec_names[vi]} steers {len(off)} site(s) this server did not record "
                    f"for steering (first: {self.sites[off[0]][0]}.{self.sites[off[0]][1]}); "
                    f"LIVECTL_GRAPH_STEER_SITES={cfg.steer_sites}")
            key = ("v", p.shas[p.vec_meta[vi]["adapter"]], tuple(sorted(rows)))

            def fill(slot, rows=rows):
                for s in gs.steer_set:
                    r = rows.get(s)
                    if r is None:
                        gs.Bv[s][slot].zero_()
                    else:
                        gs.Bv[s][slot].copy_(torch.from_numpy(r))
            slot = gs.vbank.acquire(key, fill)
            p.g_refs.append((gs.vbank, slot))
            p.g_vslot.append(slot)
        p.g_vslot_np = np.asarray(p.g_vslot, dtype=np.int64)
        # -- conditional steering (monitor action "steer")
        p.g_cond = []                # [(monitor index, bank slot, threshold)]
        dup = {}
        for mi, m in enumerate(p.monitors):
            if not (m["action"] == "steer" and m["steer_scale"]):
                continue
            if not cfg.inline:
                raise GraphUnsupported(
                    f"graph mode: monitor {m['name']} uses action=steer (decided at every site), which this server "
                    f"did not record (LIVECTL_GRAPH_LEVEL={cfg.level}); start it with LIVECTL_GRAPH_LEVEL=full")
            off = sorted(set(mon_sites[mi]) - gs.cond_set)
            if off:
                raise GraphUnsupported(
                    f"graph mode: monitor {m['name']} (action=steer) observes {len(off)} site(s) this server did "
                    f"not record for conditional steering (first: {self.sites[off[0]][0]}.{self.sites[off[0]][1]}); "
                    f"LIVECTL_GRAPH_COND_SITES={cfg.cond_sites}, LIVECTL_GRAPH_STEER_SITES={cfg.steer_sites}")
            base = (p.shas[m["adapter"]], tuple(mon_sites[mi]), float(m["steer_scale"]))
            n = dup[base] = dup.get(base, 0) + 1
            ents = {si: next(e for e in p.per_site[si] if e[0] == mi) for si in mon_sites[mi]}

            def fill(slot, ents=ents):
                for s in gs.cond_set:
                    e = ents.get(s)
                    if e is None:
                        gs.cDt[s][:, slot].zero_()
                        gs.cpn[s][slot] = 0.0
                        gs.cspan[s][slot] = 1.0
                        gs.Bc[s][slot].zero_()
                    else:
                        gs.cDt[s][:, slot].copy_(torch.from_numpy(e[1].astype(np.float32)).to(dev).to(dt))
                        gs.cpn[s][slot] = float(e[2])
                        gs.cspan[s][slot] = float(e[3])
                        # as in eager mode: the injected vector is the direction scaled in float32, in the
                        # activation dtype
                        gs.Bc[s][slot].copy_(torch.from_numpy(e[5]).to(dev).to(dt).float())
            slot = gs.cbank.acquire(("c",) + base + (n,), fill)
            p.g_refs.append((gs.cbank, slot))
            p.g_cond.append((mi, slot, np.float32(m["threshold"])))
        if p.g_cond:
            cs = sorted({si for mi, _, _ in p.g_cond for si in mon_sites[mi]})
            p.g_cond_sites, p.g_cond_key = cs, ("zc",) + tuple(cs)
            obs = np.zeros((len(cs), 1, len(p.g_cond)), dtype=bool)
            for j, (mi, _, _) in enumerate(p.g_cond):
                for a, si in enumerate(cs):
                    obs[a, 0, j] = si in mon_sites[mi]
            p.g_cond_obs = torch.from_numpy(obs).to(dev)
            p.g_cond_slots = torch.tensor([c for _, c, _ in p.g_cond], device=dev, dtype=torch.long)
            p.g_cond_thr = torch.tensor([float(t) for _, _, t in p.g_cond], device=dev, dtype=f32)
        # -- same-token rules
        p.g_same = {}                # rule index -> (decision site, rule slot, sign, value in sign space)
        dup = {}
        for ri in p.same_rules:
            r = p.rules[ri]
            d = p.vec_first_site[r["vec"]]
            if d not in gs.kDt:
                have = ", ".join(f"{self.sites[x][0]}.{self.sites[x][1]}" for x in gs.decide) or "none"
                raise GraphUnsupported(
                    f"graph mode: rule {r['name']} (timing=same) must decide at site "
                    f"{self.sites[d][0]}.{self.sites[d][1]}, the first site of vector '{r['vector']}', but this "
                    f"server recorded decision points only at: {have}. Start it with LIVECTL_GRAPH_DECIDE "
                    f"listing that site, move the vector's first site, or use timing=next.")
            if cfg.same == 0:
                raise GraphUnsupported("graph mode: same-token rules are disabled (LIVECTL_GRAPH_SAME=0)")
            before = [si for si in mon_sites[r["mon"]] if si <= d]
            vslot = p.g_vslot[r["vec"]]
            base = (p.shas[p.monitors[r["mon"]]["adapter"]], tuple(before), d, vslot, r["op"], r["value"])
            n = dup[base] = dup.get(base, 0) + 1
            ents = {si: next(e for e in p.per_site[si] if e[0] == r["mon"]) for si in before}

            def fill(slot, ents=ents, d=d, vslot=vslot, nb=len(before)):
                gs.kDt[d][:, :, slot].zero_()
                gs.kpn[d][:, 0, slot] = 0.0
                gs.kspan[d][:, 0, slot] = 1.0
                for si, e in ents.items():
                    gs.kDt[d][si, :, slot].copy_(torch.from_numpy(e[1].astype(np.float32)).to(dev).to(dt))
                    gs.kpn[d][si, 0, slot] = float(e[2])
                    gs.kspan[d][si, 0, slot] = float(e[3])
                gs.kcnt[d][slot] = float(max(nb, 1))
                for dd in gs.kmap:                       # a rule slot acts at exactly one decision site
                    gs.kmap[dd][slot].zero_()
                gs.kmap[d][slot, vslot] = 1.0
            slot = gs.kbank.acquire(("k",) + base + (n,), fill)
            p.g_refs.append((gs.kbank, slot))
            sgn = np.float32(1.0 if r["op"] in (">=", ">") else -1.0)
            val = np.float32(np.float32(r["value"]) * sgn)
            if r["op"] in (">", "<"):                    # strict comparison in sign space
                val = np.nextafter(val, np.float32(np.inf))
            p.g_same[ri] = (d, slot, sgn, val)
        p.g_steers = bool(p.n_vec or p.g_cond)
        p.g_use_q = bool(p.g_cond or p.g_same)
        p.g_slot_needed = bool(p.n_mon or p.g_steers)
        # a block decision changes what this very step samples, so its read-back cannot be postponed
        p.g_sync = any(m["action"] == "block" for m in p.monitors) or any(r["do"] == "block" for r in p.rules)

    def _check_sub_spec(self, spec):
        """Graph mode decides per-token loop rules after the step (one token later), as the vector rules; a
        rule that decides inside the forward pass is refused rather than run differently."""
        for r in spec.get("rules") or []:
            if r.get("do") == "loop" and r.get("timing", "next") == "same":
                raise GraphUnsupported(f"graph mode: loop rule {r.get('name')!r} has timing=same (decide inside the "
                                       f"forward pass); use timing=next (applied from the next token) or the eager "
                                       f"mode")

    def _release_slots(self, p):
        for bank, slot in getattr(p, "g_refs", ()):
            bank.release(slot)
        p.g_refs = []

    def _drop_profile(self, p):
        super()._drop_profile(p)
        p.g_dropped = True
        if getattr(p, "g_users", 0) <= 0:
            self._release_slots(p)

    def _describe(self, p, **extra):
        d = super()._describe(p, **extra)
        if getattr(p, "sub", False):
            d["graph"] = {"sub_batch": True}
            return d
        d["graph"] = {"vector_slots": list(p.g_vslot), "cond_slots": [c for _, c, _ in p.g_cond],
                      "same_slots": {p.rules[ri]["name"]: v[1] for ri, v in p.g_same.items()}}
        return d

    # ------------------------------------------------------------------- requests ----

    def add_request(self, key, args, eos=1):
        name = args.get(K_PROFILE)
        prof = self.profiles.get(name) if name else None
        if args.get(K_LOOPS) is not None or getattr(prof, "sub", False) or (
                self.cfg is not None and self.cfg.level == "off"):
            if self.sub is None:
                rs = super().add_request(key, {k: v for k, v in args.items() if k != K_LOOPS}, eos)
                if rs is not None:
                    why = getattr(self, "sub_unavailable", None) or (
                        "layer loops are not available yet (the sub-batch controller is attached after the warm-up)")
                    self._fail(rs, "validation_error", "livectl: " + why)
                return rs
            rs = self.sub.add_request(key, args, eos)
            if rs is not None:
                rs.sub = True
            return rs
        rs = super().add_request(key, args, eos)
        if rs is None:
            return None
        if rs.prof is not None and rs.failed is None:
            rs.gx = rs.prof
            rs.prof.g_users += 1
        return rs

    def _attach_extras(self, rs, args):
        if args.get(K_LOOPS) is not None:
            raise LoopError("lc_loops: internal routing error (graph-mode loop requests are served by the sub-batch)")
        super()._attach_extras(rs, args)

    def finish_request(self, key):
        rs = self.req.get(key)
        if rs is not None and rs.sub:
            self.sub.finish_request(key)
            self.subrun.release(key)
            return
        if key in self._pend_n:
            self._drain()
        rs = self.req.get(key)
        super().finish_request(key)
        if rs is not None and rs.gx is not None:
            p, rs.gx = rs.gx, None
            p.g_users -= 1
            if p.g_dropped and p.g_users <= 0:
                self._release_slots(p)

    # ------------------------------------------------------------- pass handling ----

    def begin_pass(self, rows, T, T_pad, R):
        """Same contract as Core.begin_pass.  Only buffer contents change."""
        c = self.counters
        c["passes"] += 1
        self._logit_ops = None
        gs, cfg = self.gs, self.cfg
        t_begin = time.perf_counter()
        # decisions of earlier passes (rules, hold) feed this one; passes nobody is waiting for are picked up
        # only if their numbers have already arrived
        self._drain(must_only=True)
        self._logit_ops = None
        if gs.armed is not None:           # a pass that never reached end_pass
            gs.disarm()
        groups = {}
        for row in rows:
            key, b, s, e, ph = row[:5]
            rs = self.req.get(key)
            if rs is None or rs.prof is None or rs.failed is not None:
                continue
            g = groups.get(id(rs.prof))
            if g is None:
                g = groups[id(rs.prof)] = _Group()
                g.prof, g.states, g.rows, g.phase, g.last_tok, g.slot_of_tok = rs.prof, [], [], [], [], []
            g.states.append(rs)
            g.rows.append(b)
            g.phase.append(ph)
            g.last_tok.append(e - 1)
            g.slot_of_tok.append((s, e))
        if not groups:
            self.batch = None
            return
        c["active_passes"] += 1
        bt = _Batch()
        bt.T, bt.T_pad, bt.R = int(T), int(T_pad), int(R)
        bt.hit, bt.groups = set(), list(groups.values())
        bt.lp, bt.rowinfo, bt.cap = None, {}, None
        RC, rc1 = cfg.rows, gs.rc1
        T = int(T)
        too_long = T > cfg.max_tokens
        gs.staging_ready()
        idx = gs.idx_np
        idx[:rc1] = 0
        if not too_long:
            idx[rc1:rc1 + T] = RC
        W = gs.W_np
        W[:] = 0.0
        Q = gs.Q_np
        if gs.q_host_dirty:
            Q[:] = gs.Q0_np
            gs.q_host_dirty = False
        use_q = False
        slot = 0
        defer = self.allow_defer and not too_long
        lazy = True
        for g in bt.groups:
            p = g.prof
            n = g.n = len(g.rows)
            g.M, g.acc, g.cnt, g.cnt_t = [], None, [0] * p.n_mon, None
            g.steer_gain = g.C = g.Cn = g.active = g.gain_t = None
            g.any_coef = False
            g.same, g.same_mask, g.same_loop = [], {}, {}
            same = self._rule_state(g)
            g.same = [ri for ri, _ in same]
            elig = dict(same)
            slots = []
            if p.g_sync:
                defer = False
            if p.rules:
                lazy = False               # the next pass needs this one's decisions
            for i, rs in enumerate(g.states):
                if rs.stop or rs.force_next or rs.forcing or rs.score or rs.capture is not None \
                        or self.observed(rs) == 0:
                    defer = False
                if too_long:
                    self._fail(rs, "livectl_graph_tokens",
                               f"livectl: this forward pass has {T} token rows, more than the {cfg.max_tokens} the "
                               f"recorded buffers were sized for")
                    slots.append(RC)
                    continue
                if not p.g_slot_needed and rs.capture is None:
                    slots.append(RC)
                    continue
                if slot >= RC:
                    defer = False
                    c["graph_rows_refused"] += 1
                    self._fail(rs, "livectl_graph_rows",
                               f"livectl: more than {RC} requests with a profile in one forward pass; start the "
                               f"server with a larger LIVECTL_GRAPH_ROWS")
                    slots.append(RC)
                    continue
                j = slot
                slot += 1
                slots.append(j)
                a, e = g.slot_of_tok[i]
                idx[j] = e - 1
                if p.g_steers:
                    idx[rc1 + a:rc1 + e] = j
                if p.n_vec:
                    np.add.at(W[j], p.g_vslot_np, g.Cn[i])
                if p.g_cond:
                    use_q = True
                    for (_mi, cs, thr) in p.g_cond:
                        Q[j, gs.ccols[0] + cs] = thr
                        Q[j, gs.ccols[1] + cs] = rs.steer_gain
                for ri, ok in elig.items():
                    if ok[i]:
                        use_q = True
                        d, ks, sgn, val = p.g_same[ri]
                        r = p.rules[ri]
                        Q[j, gs.kcols[0] + ks] = sgn
                        Q[j, gs.kcols[1] + ks] = val
                        Q[j, gs.kcols[2] + ks] = rs.rule_scale.get(ri, r["signed"]) * rs.gain
                if rs.capture is not None and g.phase[i] != "prefill_partial" and (
                        (rs.captured is None and g.phase[i] == "prefill")
                        or (rs.capture_steps is not None and len(rs.capture_steps) < CAPTURE_STEPS_MAX)):
                    rs.capbuf = {}
            g.slots = slots
        gs.q_host_dirty = use_q
        if not too_long:
            gs.arm(T, use_q)
        # defer: the read-back need not be evaluated before this step samples;
        # "must": ... but it must be before the next pass is prepared
        bt.defer, bt.info = defer, {"must": not (defer and lazy)}
        self.batch = bt
        self.perf["passes"] += 1
        self.perf["begin"] += time.perf_counter() - t_begin

    def abort_pass(self):
        """The current pass will not reach end_pass.  (A pass whose read-back is pending is not affected.)"""
        self.batch = None
        self._logit_ops = None
        if self.gs is not None:
            self.gs.disarm()

    def idle_pass(self):
        """A forward pass without livectl requests.  The buffers are neutral between passes, so nothing to do."""
        if self.batch is not None or (self.gs is not None and self.gs.armed is not None):
            self.abort_pass()

    def _group_tensor(self, g):
        """[slots + 1, monitors + (1 if conditional steering) + same-token rules that could decide], on the
        device.  Computed for every slot row -- the host picks the rows of this group -- so that no index has
        to be sent to the device."""
        gs, p = self.gs, g.prof
        parts = []
        if p.n_mon:
            L = gs.stack(p.g_site_key, p.g_site_list)                                # [Sp, slots + 1, H]
            z = (torch.bmm(L, p.g_Dt).float() - p.g_pn) / p.g_span                   # [Sp, slots + 1, M]
            parts.append(z.sum(0) / p.g_cnt)
        if p.g_cond:
            zc = gs.stack(p.g_cond_key, p.g_cond_sites, gs.zc)                       # [Sc, slots + 1, cond bank]
            hit = (zc.index_select(2, p.g_cond_slots) >= p.g_cond_thr) & p.g_cond_obs
            parts.append(hit.sum((0, 2)).float()[:, None])
        for ri in g.same:
            d, ks = p.g_same[ri][:2]
            parts.append((gs.kout[d][:, ks] != 0).float()[:, None])
        return torch.cat(parts, 1) if parts else None

    def end_pass(self):
        bt = self.batch
        if bt is None:
            self.batch = None
            return []
        gs, pf = self.gs, self.perf
        t0 = time.perf_counter()
        self.batch = None
        try:
            tens = [self._group_tensor(g) for g in bt.groups]
            flat = [torch.cat([gs.tick0, gs.tick1]).double()] + [t.double().reshape(-1) for t in tens if t is not None]
            flat = torch.cat(flat)
            n = int(flat.shape[0])
            if gs.cuda:
                # device -> pinned host memory without waiting; the event marks "the numbers have arrived"
                size = 1024
                while size < n:
                    size *= 2
                free = self._pool.get(size)
                buf = free.pop() if free else torch.zeros(size, dtype=torch.float64).pin_memory()
                buf[:n].copy_(flat, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
            else:
                buf, ev = flat.clone(), None
            bt.info.update(n=n, shapes=[None if t is None else tuple(t.shape) for t in tens], buf=buf, ev=ev)
        finally:
            # queued after the read-back, so the recorded pass and the read-back see the armed buffers
            gs.disarm()
        pf["queue"] += time.perf_counter() - t0
        self._pend.append(bt)
        for g in bt.groups:
            for rs in g.states:
                self._pend_n[rs.key] = self._pend_n.get(rs.key, 0) + 1
        if bt.defer and any(rs.stop for g in bt.groups for rs in g.states):
            bt.defer = False               # a stop arrived while the pass was running: it must act on this step
        if not bt.defer:
            return self._drain(current=True)
        self.counters["graph_deferred"] += 1
        if len(self._pend) > MAX_PENDING:
            keep = self._logit_ops
            self._evaluate(self._pend[0], deferred=True)
            self._logit_ops = keep
        return []

    def _drain(self, must_only=False, current=False, nowait=False):
        """Evaluate queued passes in order.
        must_only: wait only for passes that the next pass depends on (and those queued before them); of the
                   rest, take the ones whose numbers have already arrived.
        nowait:    never wait: take only passes whose numbers have arrived.
        current:   the newest pass is the one that just ran and its result acts on this step's sampling."""
        forced = []
        keep = self._logit_ops
        while self._pend:
            bt = self._pend[0]
            if nowait or (must_only and not any(b.info["must"] for b in self._pend)):
                ev = bt.info["ev"]
                if self._hold_lazy or (ev is not None and not ev.query()):
                    break
            last = current and len(self._pend) == 1
            forced = self._evaluate(bt, deferred=not last)
            if not last:
                # nothing of a postponed pass can act on a later step's logits; a failure found there (the
                # recording did not run) is reported through take_failed() and ends the request
                forced = []
                self._logit_ops = keep
        return forced

    def _evaluate(self, bt, deferred):
        """Wait for the numbers of the oldest queued pass, then run the per-request decisions (the code shared
        with eager mode).  Returns the rows whose token must be forced."""
        assert self._pend and self._pend[0] is bt
        self._pend.pop(0)
        for g in bt.groups:
            for rs in g.states:
                k = self._pend_n.get(rs.key, 0) - 1
                if k > 0:
                    self._pend_n[rs.key] = k
                else:
                    self._pend_n.pop(rs.key, None)
        gs, pf, info = self.gs, self.perf, bt.info
        t1 = time.perf_counter()
        if info["ev"] is not None:
            info["ev"].synchronize()
        buf = info["buf"]
        host = buf[:info["n"]].numpy().copy()
        if info["ev"] is not None:
            self._pool.setdefault(buf.shape[0], []).append(buf)
        t2 = time.perf_counter()
        pf["wait_deferred" if deferred else "wait"] += t2 - t1
        self._tick_ok = host[0] >= 1 and host[1] >= 1          # zeroed in begin_pass, incremented by the recording
        self._host = {}
        o = 2
        for g, shape in zip(bt.groups, info["shapes"]):
            if shape is not None:
                k = shape[0] * shape[1]
                rows = host[o:o + k].reshape(shape).astype(np.float32)
                self._host[id(g)] = rows[np.asarray(g.slots, dtype=np.int64)]
                o += k
            for i, rs in enumerate(g.states):
                if rs.capbuf is not None and rs.failed is None:
                    j = g.slots[i]
                    rs.capbuf = {si: gs.stash[si][j].float() for si in rs.capture}
        bt.info = None
        self.batch = bt
        try:
            forced = super().end_pass()
        finally:
            self._host = {}
            self.batch = None
        pf["decide"] += time.perf_counter() - t2
        return forced

    def observed(self, rs):
        """Number of forward passes of this request that the controller has seen (evaluated or queued)."""
        return rs.steps + self._pend_n.get(rs.key, 0)

    def trace(self, lc_id, cursor=0):
        self._drain()
        return super().trace(lc_id, cursor)

    def control(self, lc_id, s):
        self._drain()
        return super().control(lc_id, s)

    def _missing(self, bt, g):
        if self._tick_ok:
            return None
        return ("livectl: the recorded forward pass did not run the livectl operations in this step (the pass "
                "counter did not advance). The graph was recorded without the plugin, or came from a stale "
                "compile cache.")

    def _collect(self, bt, g):
        p = g.prof
        return self._host.get(id(g)), (1 if p.g_cond else 0), list(g.same)

    def handle(self, payload):
        with self.lock:
            # the engine polls "take_events" every step: it must not wait for a pass that is still running
            self._drain(nowait=payload.get("op") == "take_events")
            if self.sub is not None and self.sub.acks:
                self.acks.extend(self.sub.acks)
                self.sub.acks = []
        out = super().handle(payload)
        if payload.get("op") == "status" and out.get("ok") and self.subrun is not None:
            out["result"]["sub_batch"] = dict(self.subrun.status(), counters_eager=dict(self.sub.counters))
        if payload.get("op") == "status" and out.get("ok") and self.gs is not None:
            gs = self.gs
            out["result"]["graph_banks"] = {"vectors": [gs.vbank.used(), gs.vbank.n],
                                            "cond": [gs.cbank.used(), gs.cbank.n],
                                            "same": [gs.kbank.used(), gs.kbank.n]}
            n = max(self.perf["passes"], 1)
            out["result"]["graph_host_ms_per_pass"] = dict(
                {k: round(1000.0 * v / n, 4) for k, v in self.perf.items() if k != "passes"},
                passes=self.perf["passes"], deferred=self.counters["graph_deferred"])
        return out

    # ------------------------------------------------------------------ self-test ----

    def selftest(self, run):
        """Check that the recorded forward pass really contains the livectl operations.  `run()` must execute one
        forward pass through the path real requests take (a replayed graph where the engine uses one).

          1. the pass counter advances and every site writes its stash;
          2. (level steer / full) a small steering vector at one site changes every later site, while earlier
             sites repeat exactly;
          3. (level full) every site writes its conditional-steering probe values;
          4. decision sites write their rule output.
        """
        if not self.installed:
            raise SelfTestError("livectl self-test: hooks were not installed")
        self._drain()
        gs, cfg = self.gs, self.cfg
        if gs is None:                     # level off: nothing is recorded
            self.selftest_report = {"mode": "graph", "level": cfg.level, "ok": True, "recorded_ops": 0}
            run()
            return self.selftest_report
        gs.staging_ready()
        S = gs.S
        rep = {"mode": "graph", "level": cfg.level, "sites": S, "ok": False}
        self.selftest_report = rep
        nan = float("nan")

        def bad(msg):
            rep["error"] = msg
            gs.neutral()
            raise SelfTestError(
                "livectl self-test failed (graph mode): " + msg + f" [report: {json.dumps(rep)}]. The recorded "
                "forward pass does not contain the livectl operations, so profiles would be ignored. Make sure "
                "the plugin is loaded before the engine compiles / captures (and that no compile cache from a "
                "run without the plugin is reused). Set LIVECTL_SELFTEST=warn to start anyway (profile requests "
                "then fail with an error).")

        def one(prep=None):
            for t in gs.stash:
                t.fill_(nan)
            for t in gs.zc:
                if t is not None:
                    t.fill_(nan)
            for t in gs.kout.values():
                t.fill_(nan)
            gs.neutral()
            if prep is not None:
                prep()
            a = gs.ticks()
            try:
                run()
            finally:
                gs.neutral()
            b = gs.ticks()
            sig = torch.stack([t[0] for t in gs.stash], 0).float().cpu().numpy()      # slot 0 = token row 0
            return (b[0] - a[0], b[1] - a[1]), sig

        d0, a0 = one()
        rep["ticks"] = list(d0)
        if d0[0] < 1 or d0[1] < 1:
            bad(f"the pass counters advanced by {list(d0)} in one forward pass (expected at least 1 each)")
        dead = [s for s in range(S) if not np.isfinite(a0[s]).all()]
        if dead:
            bad(f"{S - len(dead)} of {S} probe sites wrote their output in a plain forward pass")
        absmean = np.abs(a0).mean(1)
        rep["site_abs_mean_first"] = [float(x) for x in absmean[:4]]
        if gs.cond_set:
            deadz = [s for s in gs.cond_set if not bool(torch.isfinite(gs.zc[s]).all())]
            if deadz:
                bad(f"{len(gs.cond_set) - len(deadz)} of {len(gs.cond_set)} sites wrote conditional-steering "
                    f"probe values")
        rep["steer_sites"], rep["cond_sites"] = len(gs.steer_set), len(gs.cond_set)
        deadk = [d for d in gs.decide if not bool(torch.isfinite(gs.kout[d]).all())]
        if deadk:
            bad(f"{len(gs.decide) - len(deadk)} of {len(gs.decide)} decision sites wrote their output")
        rep["decision_sites"] = len(gs.decide)
        if gs.steer_set:
            tgt = next((s for s in sorted(gs.steer_set) if s < S - 1 and absmean[s] > 1e-8), None)
            if tgt is None:
                bad("no probe site carries a non-zero activation in the self-test pass")
            rep["steer_site"] = f"{self.sites[tgt][0]}.{self.sites[tgt][1]}"
            saved = gs.Bv[tgt][0].clone()

            def prep():
                gs.Bv[tgt][0].copy_(torch.from_numpy(a0[tgt]).to(self.device))
                gs.W[0, 0] = 0.05
                gs.idx[gs.rc1:] = 0                      # every token row -> slot 0
            try:
                _, a1 = one(prep)
            finally:
                gs.Bv[tgt][0].copy_(saved)
            rel = np.abs(a1 - a0).mean(1) / (absmean + 1e-9)
            rep["repeat_max_rel"] = float(rel[:tgt + 1].max())
            rep["steer_effect_max_rel"] = float(rel[tgt + 1:].max())
            if not np.isfinite(rel).all():
                bad("a site did not write its output in the steered pass")
            if rep["repeat_max_rel"] > 1e-2:
                bad("the same forward pass gave different activations twice (the self-test pass is not repeatable)")
            if rep["steer_effect_max_rel"] < 1e-6:
                bad("a small steering at one site did not change any later site")
            _, a2 = one()
            rep["neutral_again_max_rel"] = float((np.abs(a2 - a0).mean(1) / (absmean + 1e-9)).max())
            if rep["neutral_again_max_rel"] > 1e-2:
                bad("after steering was switched off the activations did not return to the plain values")
        rep["ok"] = True
        return rep


def want_graph(engine_records):
    """Which controller to use.  LIVECTL_MODE = auto (default) | eager | graph.
    auto: the recorded-graph controller when the engine compiles or captures its forward pass, else the eager one."""
    m = os.environ.get("LIVECTL_MODE", "auto").lower()
    if m not in ("auto", "eager", "graph"):
        raise ValueError("livectl: LIVECTL_MODE must be auto, eager or graph")
    return m == "graph" or (m == "auto" and bool(engine_records))
