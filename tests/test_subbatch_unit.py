# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
Engine-free tests of graph-mode layer loops (the "sub-batch", livectl_core.graph + vllm/livectl_vllm/subrun.py).

The engine is played by a small float64 transformer with real KV slots (the toy of test_core_unit.py):

  1. the "recorded" base pass runs the whole batch through the plain model (no livectl code runs in it);
  2. the requests with a loop are computed again on their own rows, through the eager controller, and their rows
     of the output are replaced;
  3. per-visit caches are separate tensors that only those rows write.

Checked: requests without a loop are bit-identical to the plain model (outputs and their KV slots), looping
requests equal the eager-mode controller and the independent mlxcel-style reference, per-visit caches are only
written at looping requests' slots, mixed schedules in one batch, routing and failure reporting.

  python tests/test_subbatch_unit.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "core"))
sys.path.insert(0, HERE)

from livectl_core.core import Core  # noqa: E402
from livectl_core.graph import GraphCore  # noqa: E402
from livectl_core.loops import normalize_loops  # noqa: E402
from test_core_unit import N, SPECS, TOKS, Cache, Toy, ToyAdapter, reference  # noqa: E402


class PoolAdapter(ToyAdapter):
    """Per-visit caches are fresh tensors (the pool); record which slots they were written at."""

    def __init__(self, model):
        super().__init__(model)
        self.visits = []

    def alloc(self, L):
        c = Cache()
        self.visits.append(c)
        return c


class FakeSubRun:
    """The engine adapter's part (subrun.py): run the sub-batch rows again through the eager controller."""

    def __init__(self, model, sub, state):
        self.model, self.sub, self.st = model, sub, state
        self.released = []
        self.calls = 0

    def describe(self):
        return {"toy": True}

    def status(self):
        return {"calls": self.calls}

    def release(self, key):
        self.released.append(key)

    def run(self, ib, hidden, rows, groups):
        out = []
        for keys in groups:
            toks, slot, vis, sub_rows, o = [], [], [], [], 0
            for j, k in enumerate(keys):
                b, s, e, ph, pfx = rows[k]
                toks += ib["toks"][s:e]
                slot += ib["slot"][s:e]
                vis += ib["visible"][s:e]
                sub_rows.append((k, j, o, o + e - s, ph, pfx))
                o += e - s
            self.sub.begin_pass(sub_rows, o, o, len(keys))
            with torch.no_grad():
                h = self.model(torch.tensor(toks), {"slot": torch.tensor(slot), "visible": vis})
            self.sub.end_pass()
            o = 0
            for k in keys:
                b, s, e, ph, pfx = rows[k]
                hidden[s:e] = h[o:o + e - s]
                o += e - s
            ops, self.sub._logit_ops = self.sub._logit_ops, None
            out.append(([rows[k][0] for k in keys], ops))
            self.calls += 1
        return out, []


class GraphHarness:
    """Plays vLLM in graph mode with the sub-batch attached."""

    def __init__(self, model=None):
        self.model = model or Toy().eval()
        self.core = GraphCore("toy")
        prev = os.environ.get("LIVECTL_GRAPH_LEVEL")
        os.environ["LIVECTL_GRAPH_LEVEL"] = "off"
        try:
            self.core.install(self.model)
        finally:
            if prev is None:
                os.environ.pop("LIVECTL_GRAPH_LEVEL", None)
            else:
                os.environ["LIVECTL_GRAPH_LEVEL"] = prev
        self.pool = PoolAdapter(self.model)
        sub = Core("toy")
        sub.install(self.model, self.pool)
        self.subrun = FakeSubRun(self.model, sub, self)
        self.core.attach_sub(sub, self.subrun)
        self.reqs, self.next_slot = {}, 0

    def add(self, key, toks, loops=None):
        self.reqs[key] = {"toks": list(toks), "base": self.next_slot, "done": 0}
        self.next_slot += len(toks) + 2
        if loops is not None:
            self.core.add_request(key, {"lc_loops": loops})

    def step(self, plan):
        toks, slot, vis, rows, o = [], [], [], [], 0
        for b, (key, n) in enumerate(plan):
            r = self.reqs[key]
            for j in range(r["done"], r["done"] + n):
                toks.append(r["toks"][j])
                slot.append(r["base"] + j)
                vis.append(torch.arange(r["base"], r["base"] + j + 1))
            rows.append((key, b, o, o + n, "prefill" if r["done"] == 0 else "decode", 0))
            o += n
        sub_rows = [x for x in rows if x[0] in self.core.req and self.core.req[x[0]].sub]
        self.core.sub_begin(sub_rows)
        with torch.no_grad():                    # the recorded pass: plain model, every row
            x = self.model(torch.tensor(toks), {"slot": torch.tensor(slot), "visible": vis})
        self.core.sub_run({"toks": toks, "slot": slot, "visible": vis}, x, lambda b: b)
        out, o = {}, 0
        for key, n in plan:
            out[key] = x[o:o + n].clone()
            self.reqs[key]["done"] += n
            o += n
        return out


def plain_run(model, prompts, decode):
    """Every request without loops, through the same step plan: outputs and the KV cache contents."""
    h = GraphHarness(model)
    for k, t in prompts.items():
        h.add(k, t)
    outs = {k: [] for k in prompts}
    for plan in decode:
        for k, v in h.step(plan).items():
            outs[k].append(v)
    return outs, h


def eager_run(model, prompts, loops, decode):
    from test_core_unit import Harness
    h = Harness()
    h.model.load_state_dict(model.state_dict())
    for k, t in prompts.items():
        h.add(k, t, loops.get(k))
    outs = {k: [] for k in prompts}
    for plan in decode:
        for k, v in h.step(plan).items():
            outs[k].append(v)
    return outs


def _plans(prompts, n_decode):
    plans = [[(k, len(t) - n_decode) for k, t in prompts.items()]]
    for _ in range(n_decode):
        plans.append([(k, 1) for k in prompts])
    return plans


def test_mixed_batch():
    torch.manual_seed(1)
    model = Toy().eval()
    names = ["plain", None, "kv_owner_and_readers", None, "two_blocks", "birkhoff", None, "plain"]
    prompts = {f"r{i}": [(t * (i + 3)) % 50 for t in TOKS] for i in range(len(names))}
    loops = {f"r{i}": SPECS[n] for i, n in enumerate(names) if n}
    plans = _plans(prompts, 4)
    base, ph = plain_run(model, prompts, plans)
    g = GraphHarness(model)
    for k, t in prompts.items():
        g.add(k, t, loops.get(k))
    outs = {k: [] for k in prompts}
    for plan in plans:
        for k, v in g.step(plan).items():
            outs[k].append(v)
    ref_eager = eager_run(model, prompts, loops, plans)
    for k in prompts:
        got = torch.cat(outs[k])
        if k in loops:
            assert g.core.req[k].sub, f"{k} should be served by the sub-batch"
            # (not bit-equal: the eager harness computes every request in one batch, the sub-batch only its rows)
            assert torch.allclose(got, torch.cat(ref_eager[k]), rtol=0, atol=1e-9), f"{k}: sub-batch != eager"
            blocks, _ = normalize_loops(loops[k], N)
            ref = reference(model, prompts[k], blocks)
            assert torch.allclose(got, ref, rtol=0, atol=1e-9), f"{k}: sub-batch != mlxcel-style reference"
        else:
            assert k not in g.core.req, f"{k} has no livectl option and must not be tracked"
            assert torch.equal(got, torch.cat(base[k])), f"{k}: a request without a loop changed"
    # KV slots of requests without a loop are those of the plain run, bit for bit
    for k, r in g.reqs.items():
        if k in loops:
            continue
        sl = slice(r["base"], r["base"] + len(prompts[k]))
        for L in range(N):
            assert torch.equal(g.model.caches[L].k[sl], ph.model.caches[L].k[sl]), f"{k}: KV of layer {L} changed"
    # per-visit caches were written only at looping requests' slots
    loop_slots = set()
    for k in loops:
        r = g.reqs[k]
        loop_slots.update(range(r["base"], r["base"] + len(prompts[k])))
    for c in g.pool.visits:
        used = set(torch.nonzero(c.k.abs().sum(1)).flatten().tolist())
        assert used <= loop_slots, f"a per-visit cache was written at non-looping slots {sorted(used - loop_slots)}"
    assert g.subrun.calls > 0
    nsched = len({n for n in names if n})
    print(f"mixed batch: {len(loops)} looping ({nsched} schedules) + {len(prompts) - len(loops)} plain requests; plain "
          f"outputs and KV bit-identical, loops == eager controller == reference, {len(g.pool.visits)} visit caches "
          f"touched only at looping slots")


def test_finish_and_failures():
    g = GraphHarness()
    g.add("a", TOKS, SPECS["plain"])
    g.add("b", TOKS, [{"start": 1, "end": 3, "repeats": 2, "bogus": 1}])
    assert g.core.req["a"].sub and g.core.req["b"].failed, "a bad loop spec must fail the request"
    f = g.core.take_failed()
    assert "b" in f and "unknown keys" in f["b"][1], f
    g.step([("a", len(TOKS))])
    g.core.finish_request("a")
    assert "a" not in g.core.req and "a" in g.subrun.released
    # profiles with loops are built for the sub-batch; registration and listing work as for other profiles
    r = g.core.register({"name": "lp", "layer_loops": SPECS["two_blocks"]})
    assert r["name"] == "lp" and g.core.profiles["lp"].sub
    g.core.add_request("c", {"lc_profile": "lp"})
    assert g.core.req["c"].sub and len(g.core.req["c"].loops) == 3
    print("finish releases the pool; bad specs fail loudly; loop profiles register for the sub-batch")


if __name__ == "__main__":
    for t in (test_mixed_batch, test_finish_and_failures):
        t()
    print("all sub-batch tests passed")
