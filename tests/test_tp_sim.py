#!/usr/bin/env python3
# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
Engine-free simulation of tensor parallelism (TP = 2) on one device (CPU, float64).

What the engines do under tensor parallelism, and what livectl relies on:

* every rank holds a shard of each layer: attention heads (q/k/v columns, o rows) and MLP columns/rows; the
  partial outputs of o_proj and down_proj are summed across ranks (all-reduce), so the residual stream -- and the
  normed outputs livectl reads and steers (post_attention_layernorm / post_feedforward_layernorm) -- is the same
  tensor on every rank;
* every rank holds the KV cache of its own heads only;
* every rank runs its own livectl controller on its own shard (the plugin is loaded in every worker / scheduler,
  and control calls go to every rank).

Here two "ranks" run in two threads, each with its own shard of a toy transformer, its own KV caches and its own
livectl Core; the all-reduce is a barrier that sums the two partial outputs in a fixed order (so both ranks get the
same bits, as NCCL gives).  A profile with a monitor, a steering vector and a layer loop that covers a KV-owner and
a KV-shared layer runs on both ranks, prompt and decode steps, and is compared with the same model unsharded
(TP = 1).  Checked:

  1. both ranks produce bit-identical hidden states and identical probe values (the controllers stay in lock-step:
     same decisions, same number of collective calls -- a divergence would deadlock the barrier, reported here as a
     timeout);
  2. the TP = 2 result equals the TP = 1 result to float64 precision (1e-9).

  python test_tp_sim.py
"""
import base64
import json
import os
import struct
import sys
import threading

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
from livectl_core.core import Core  # noqa: E402

H, NH, N, SLOTS = 12, 4, 8, 128      # hidden, heads, layers, KV slots
D = H // NH
OWNER = {6: 3, 7: 4}                 # KV-shared layers (Gemma 4 style)
DT = torch.float64
torch.manual_seed(0)


class Group:
    """All-reduce across simulated ranks: a barrier, then every rank sums the partial outputs in rank order."""

    def __init__(self, n):
        self.n = n
        self.bar = threading.Barrier(n, timeout=60) if n > 1 else None
        self.buf = [None] * n
        self.calls = [0] * n

    def allreduce(self, r, x):
        self.calls[r] += 1
        if self.n == 1:
            return x
        self.buf[r] = x
        self.bar.wait()
        s = self.buf[0].clone()
        for i in range(1, self.n):
            s = s + self.buf[i]
        self.bar.wait()
        return s


class Cache:
    def __init__(self, width):
        self.k = torch.zeros(SLOTS, width, dtype=DT)
        self.v = torch.zeros(SLOTS, width, dtype=DT)


class Attn(nn.Module):
    def __init__(self, shared, tp, rank, group):
        super().__init__()
        self.hl = NH // tp
        w = self.hl * D
        self.q, self.k, self.v = (nn.Linear(H, w, bias=False, dtype=DT) for _ in range(3))
        self.o = nn.Linear(w, H, bias=False, dtype=DT)
        self.shared, self.rank, self.group = shared, rank, group
        self.kv_cache = None

    def forward(self, x, meta):
        q = self.q(x).view(-1, self.hl, D)
        c = self.kv_cache
        if not self.shared:
            c.k[meta["slot"]] = self.k(x)
            c.v[meta["slot"]] = self.v(x)
        out = torch.zeros_like(q)
        for t, vis in enumerate(meta["visible"]):
            kk = c.k[vis].view(-1, self.hl, D)
            vv = c.v[vis].view(-1, self.hl, D)
            w = torch.softmax(torch.einsum("shd,hd->hs", kk, q[t]) / D ** 0.5, -1)
            out[t] = torch.einsum("hs,shd->hd", w, vv)
        return self.group.allreduce(self.rank, self.o(out.reshape(len(x), -1)))


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(H, dtype=DT) + 0.5)

    def forward(self, x):
        return x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * self.weight


class Mlp(nn.Module):
    def __init__(self, tp, rank, group):
        super().__init__()
        self.up = nn.Linear(H, 2 * H // tp, dtype=DT)
        self.down = nn.Linear(2 * H // tp, H, bias=False, dtype=DT)
        self.bias = nn.Parameter(torch.zeros(H, dtype=DT))
        self.rank, self.group = rank, group

    def forward(self, x):
        return self.group.allreduce(self.rank, self.down(torch.tanh(self.up(x)))) + self.bias


class Layer(nn.Module):
    def __init__(self, i, tp, rank, group):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.attn = Attn(i in OWNER, tp, rank, group)
        self.input_layernorm, self.post_attention_layernorm = Norm(), Norm()
        self.pre_feedforward_layernorm, self.post_feedforward_layernorm = Norm(), Norm()
        self.mlp = Mlp(tp, rank, group)

    def forward(self, x, meta):
        h = x + self.post_attention_layernorm(self.self_attn.attn(self.input_layernorm(x), meta))
        return h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))


class Toy(nn.Module):
    def __init__(self, tp=1, rank=0, group=None):
        super().__init__()
        self.group = group or Group(1)
        self.emb = nn.Embedding(50, H, dtype=DT)
        self.layers = nn.ModuleList([Layer(i, tp, rank, self.group) for i in range(N)])
        width = (NH // tp) * D
        self.caches = [Cache(width) for _ in range(N)]
        self.width = width
        for i, l in enumerate(self.layers):
            l.self_attn.attn.kv_cache = self.caches[OWNER.get(i, i)]

    def forward(self, toks, meta):
        x = self.emb(toks)
        for l in self.layers:
            x = l(x, meta)
        return x


def shard_state(full, tp, rank):
    """The rank's shard of the full model's weights (column-parallel q/k/v/up, row-parallel o/down)."""
    sd = {}
    w = (NH // tp) * D
    f = 2 * H // tp
    for k, v in full.state_dict().items():
        if k.endswith(("attn.q.weight", "attn.k.weight", "attn.v.weight")):
            v = v[rank * w:(rank + 1) * w]
        elif k.endswith("attn.o.weight"):
            v = v[:, rank * w:(rank + 1) * w]
        elif k.endswith("mlp.up.weight"):
            v = v[rank * f:(rank + 1) * f]
        elif k.endswith("mlp.up.bias"):
            v = v[rank * f:(rank + 1) * f]
        elif k.endswith("mlp.down.weight"):
            v = v[:, rank * f:(rank + 1) * f]
        sd[k] = v.clone()
    return sd


class Adapter:
    def __init__(self, model):
        self.layers = list(model.layers)
        self.width = model.width
        self._saved = {}

    def owner(self, L):
        return OWNER.get(L, L)

    def get_h(self, args, kwargs):
        return args[0]

    def call(self, module, args, kwargs, x, consume):
        return module(x, *args[1:], **kwargs)

    def out_h(self, out):
        return out

    def wrap_out(self, out, h, kwargs):
        return h

    def keep(self, t):
        return t

    def cache_bytes(self, L):
        return 2 * SLOTS * self.width * 8

    def alloc(self, L):
        return Cache(self.width)

    def free(self, h):
        pass

    def bind(self, L, handle):
        a = self.layers[L].self_attn.attn
        if handle is None:
            if L in self._saved:
                a.kv_cache = self._saved.pop(L)
        else:
            self._saved.setdefault(L, a.kv_cache)
            a.kv_cache = handle


def cartridge(seed):
    rng = np.random.default_rng(seed)
    head, blobs, off = {}, [], 0

    def put(name, arr):
        nonlocal off
        b = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        head[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    for layer in range(N):
        for br in ("attn", "mlp"):
            v = rng.normal(size=(H, 1)).astype(np.float32)
            v /= np.linalg.norm(v)
            put(f"layers.{layer}.{br}.B", v)
            put(f"layers.{layer}.{br}.rms", np.asarray([0.9], dtype=np.float32))
            put(f"layers.{layer}.{br}.proj_norm", np.asarray([-0.4], dtype=np.float32))
            put(f"layers.{layer}.{br}.proj_targ", np.asarray([1.3], dtype=np.float32))
    hj = json.dumps(head).encode()
    return {"b64": base64.b64encode(struct.pack("<Q", len(hj)) + hj + b"".join(blobs)).decode()}


ADAPTERS = {"joy": cartridge(1), "worry": cartridge(2)}
PROFILE = {"name": "all", "adapters": ADAPTERS,
           "monitors": [{"name": "joy", "sites": "1-7", "action": "flag"}],
           "vectors": [{"name": "w", "adapter": "worry", "sites": "2-6", "scale": 0.3}],
           "layer_loops": [{"start": 2, "end": 7, "repeats": 2, "mhc_beta": 0.35}]}
REQS = {"a": ([3, 7, 11, 2, 19, 23, 5, 31, 8], "all"), "b": ([9, 1, 4, 4, 2, 6, 7], None),
        "c": ([5, 5, 6, 10, 12, 1, 2, 3], "all")}


def run_rank(model, out, rank, err):
    try:
        core = Core("toy")
        core.install(model, Adapter(model))
        core.register(PROFILE)
        base, done = {}, {}
        nxt = 0
        for k, (toks, prof) in REQS.items():
            base[k], done[k] = nxt, 0
            nxt += len(toks) + 2
            if prof:
                core.add_request(k, {"lc_profile": prof, "lc_id": k})
        res = {k: [] for k in REQS}
        for n in [4] + [1] * 3:
            toks, slot, vis, rows, o = [], [], [], [], 0
            for b, (k, (tk, _)) in enumerate(REQS.items()):
                for j in range(done[k], done[k] + n):
                    toks.append(tk[j])
                    slot.append(base[k] + j)
                    vis.append(torch.arange(base[k], base[k] + j + 1))
                rows.append((k, b, o, o + n, "prefill" if done[k] == 0 else "decode", 0))
                o += n
            core.begin_pass(rows, o, o, len(REQS))
            with torch.no_grad():
                x = model(torch.tensor(toks), {"slot": torch.tensor(slot), "visible": vis})
            core.end_pass()
            o = 0
            for k in REQS:
                res[k].append(x[o:o + n].clone())
                done[k] += n
                o += n
        out[rank] = {"h": {k: torch.cat(v) for k, v in res.items()},
                     "trace": {k: core.trace(k)["trace"] for k in REQS if REQS[k][1]},
                     "loop": dict(core.loop.counters)}
    except Exception as e:      # noqa: BLE001
        import traceback
        err[rank] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"


def run_tp2_sim():
    full = Toy(1, 0, Group(1)).eval()
    ref, err = {}, {}
    run_rank(full, ref, 0, err)
    assert not err, err
    g = Group(2)
    shards = []
    for r in range(2):
        m = Toy(2, r, g).eval()
        m.load_state_dict(shard_state(full, 2, r))
        shards.append(m)
    out = {}
    th = [threading.Thread(target=run_rank, args=(shards[r], out, r, err)) for r in range(2)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert not err, f"a rank failed or the ranks diverged (barrier timeout): {err}"
    assert g.calls[0] == g.calls[1], f"ranks made different numbers of all-reduce calls: {g.calls}"
    for k in REQS:
        a, b, c = out[0]["h"][k], out[1]["h"][k], ref[0]["h"][k]
        assert torch.equal(a, b), f"{k}: ranks differ by {(a - b).abs().max():.3e}"
        assert torch.allclose(a, c, rtol=0, atol=1e-9), f"{k}: TP=2 differs from TP=1 by {(a - c).abs().max():.3e}"
    for k in out[0]["trace"]:
        assert out[0]["trace"][k] == out[1]["trace"][k], f"{k}: probe traces differ between ranks"
        z2 = [x[2] for x in out[0]["trace"][k]]
        z1 = [x[2] for x in ref[0]["trace"][k]]
        assert np.allclose(np.array(z2, dtype=float), np.array(z1, dtype=float), atol=1e-6), f"{k}: probes TP2 vs TP1"
    assert out[0]["loop"]["replay_calls"] > 0 and out[0]["loop"] == out[1]["loop"]
    return {"allreduce_calls_per_rank": g.calls[0], "loop_counters": out[0]["loop"],
            "max_diff_tp2_vs_tp1": max(float((out[0]["h"][k] - ref[0]["h"][k]).abs().max()) for k in REQS)}


def test_tp2_matches_tp1_and_ranks_agree():
    run_tp2_sim()


if __name__ == "__main__":
    info = run_tp2_sim()
    print("TP=2 simulation: ranks bit-identical, probes identical, TP=2 == TP=1 (1e-9):", json.dumps(info))
