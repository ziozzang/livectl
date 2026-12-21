#!/usr/bin/env python3
# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
Engine-free tests of the recorded-graph controller (`livectl_core.graph.GraphCore`).

The reference is the eager controller (`livectl_core.core.Core`, Python hooks).  Two copies of a toy model get
one controller each and are driven with the same passes: mixed batches, several profiles and plain requests in
one batch, flag / block monitors, conditional steering, vectors, next- and same-token rules with hold, live
control.  The graph controller must give the same activations, probe values, decisions and records.

The same passes are then repeated with the toy model's forward

  * replayed from a CUDA graph captured once per batch shape   (needs a GPU), and
  * compiled with torch.compile, mutating buffers included     (needs a GPU; `--compile`),

which is what the engines do in their default configuration.

  python test_graph_unit.py [--compile]      (or: pytest test_graph_unit.py)
"""
import base64
import json
import os
import struct
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
from livectl_core.core import Core  # noqa: E402
from livectl_core.graph import GraphCore, GraphUnsupported  # noqa: E402

H, N = 32, 12
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float32


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(H) + 0.5)

    def forward(self, x):
        return x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * self.weight


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.m = nn.Linear(H, H), nn.Linear(H, H)
        self.post_attention_layernorm, self.post_feedforward_layernorm = Norm(), Norm()

    def forward(self, x):
        h = x + self.post_attention_layernorm(torch.tanh(self.a(x)))
        return h + self.post_feedforward_layernorm(torch.tanh(self.m(h)))


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Layer() for _ in range(N)])

    @torch.no_grad()
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def cartridge(seed, layers=range(N), scale=1.0):
    """A direction file in mlxcel's layout (safetensors): per site B[H, 1], rms, proj_norm, proj_targ."""
    rng = np.random.default_rng(seed)
    head, blobs, off = {}, [], 0

    def put(name, arr):
        nonlocal off
        b = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        head[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    for layer in layers:
        for br in ("attn", "mlp"):
            v = rng.normal(size=(H, 1)).astype(np.float32)
            v /= np.linalg.norm(v)
            put(f"layers.{layer}.{br}.B", v)
            put(f"layers.{layer}.{br}.rms", np.asarray([0.9 * scale], dtype=np.float32))
            put(f"layers.{layer}.{br}.proj_norm", np.asarray([-0.4], dtype=np.float32))
            put(f"layers.{layer}.{br}.proj_targ", np.asarray([1.3], dtype=np.float32))
    hj = json.dumps(head).encode()
    return {"b64": base64.b64encode(struct.pack("<Q", len(hj)) + hj + b"".join(blobs)).decode()}


ADAPTERS = {"joy": cartridge(1), "worry": cartridge(2), "anger": cartridge(3)}

PROFILES = [
    {"name": "flag3", "adapters": ADAPTERS, "monitors": [
        {"name": "joy", "sites": "2-8", "action": "flag", "threshold": 0.2},
        {"name": "worry", "sites": "2-8", "action": "flag"},
        {"name": "anger", "sites": "0-11.mlp", "action": "flag"}]},
    {"name": "blk", "adapters": ADAPTERS, "monitors": [
        {"name": "joy", "sites": "2-8", "action": "block", "threshold": 0.25}]},
    {"name": "cond", "adapters": ADAPTERS, "monitors": [
        {"name": "joy", "sites": "2-8", "action": "steer", "threshold": 0.15, "steer_scale": -0.3}]},
    {"name": "cond2", "adapters": ADAPTERS, "monitors": [
        {"name": "worry", "sites": "3-9", "action": "steer", "threshold": 0.1, "steer_scale": 0.25},
        {"name": "joy", "sites": "2-8", "action": "flag"}]},
    {"name": "vec", "adapters": ADAPTERS, "vectors": [
        {"name": "v", "adapter": "joy", "sites": "4-9", "scale": -0.22}]},
    {"name": "next", "adapters": ADAPTERS,
     "monitors": [{"name": "joy", "sites": "2-8", "action": "flag"}],
     "vectors": [{"name": "calm", "adapter": "joy", "sites": "4-9", "scale": 0.0}],
     "rules": [{"name": "r", "monitor": "joy", "op": ">=", "value": 0.18, "do": "remove", "vector": "calm",
                "scale": 0.3, "hold": 2}]},
    {"name": "same", "adapters": ADAPTERS,
     "monitors": [{"name": "joy", "sites": "0-3", "action": "flag"}],
     "vectors": [{"name": "calm", "adapter": "joy", "sites": "4-9", "scale": 0.0},
                 {"name": "w", "adapter": "worry", "sites": "4-9", "scale": 0.05}],
     "rules": [{"name": "s", "monitor": "joy", "op": ">=", "value": 0.12, "do": "add", "vector": "calm",
                "scale": 0.3, "timing": "same", "hold": 1},
               {"name": "lt", "monitor": "joy", "op": "<", "value": 0.05, "do": "remove", "vector": "w",
                "scale": 0.2, "timing": "same"},
               {"name": "b", "monitor": "joy", "op": ">=", "value": 0.6, "do": "block"}]},
]
# the same closed loop without a block rule: nothing of it can change the current step's sampling, so the graph
# controller may postpone its read-back
PROFILES.append(dict(PROFILES[-1], name="same2", rules=PROFILES[-1]["rules"][:2]))


def build(kind, env=None, compiled=False, dev=None):
    torch.manual_seed(0)
    model = Toy().to(dev or DEV)
    for k, v in (env or {}).items():
        os.environ[k] = v
    os.environ.setdefault("LIVECTL_GRAPH_DECIDE", "4.attn,8.attn")
    os.environ.setdefault("LIVECTL_GRAPH_LEVEL", "full")          # the test profiles use every feature
    core = (GraphCore if kind == "graph" else Core)("toy")
    if kind == "graph":
        core.install(model, max_tokens=256, compiled=compiled)
    else:
        core.install(model)
    for spec in PROFILES:
        core.register(spec)
    return model, core


class Driver:
    """Runs a schedule of passes.  A request has a prompt of several tokens and then decodes one token per pass."""

    def __init__(self, kind, runner=None, env=None, compiled=False, dev=None):
        self.dev = dev or DEV
        self.model, self.core = build(kind, env, compiled, dev=self.dev)
        self.runner = runner or (lambda model, x: model(x))
        self.out, self.forced = [], []

    @torch.no_grad()
    def run(self, schedule, controls=None):
        core = self.core
        gen = torch.Generator().manual_seed(123)
        started = set()
        for step, batch in enumerate(schedule):
            for (rid, prof, ntok, phase) in batch:
                if rid not in started:
                    started.add(rid)
                    args = {"lc_id": rid, "lc_control": 1}
                    if prof:
                        args["lc_profile"] = prof
                    core.add_request(rid, args, eos=1)
            for (rid, s) in (controls or {}).get(step, ()):
                r = core.control(rid, s)
                assert r["success"], r
            rows, o = [], 0
            for b, (rid, prof, ntok, phase) in enumerate(batch):
                rows.append((rid, b, o, o + ntok, phase, 0))
                o += ntok
            x = torch.randn(o, H, generator=gen).to(self.dev)
            core.begin_pass(rows, o, o, len(batch))
            y = self.runner(self.model, x)
            forced = core.end_pass()
            self.out.append(y.detach().float().cpu().clone())
            self.forced.append(sorted(forced))
        return self

    def records(self):
        return {rid: self.core.trace(rid) for rid in self.core.by_id}


PROFS = ["flag3", "blk", "cond", None, "vec", "next", "same", "cond2", None, "same", "next", "cond"]
PROFS_NOBLOCK = ["flag3", "cond", None, "vec", "next", "same2", "cond2", None, "same2", "next", "cond", "vec"]


def schedule(profs=PROFS):
    sched = [[(f"r{i}", p, 3 + i % 4, "prefill") for i, p in enumerate(profs[:7])],
             [(f"r{i}", p, 1, "decode") for i, p in enumerate(profs[:7])] +
             [(f"r{i}", p, 2 + i % 3, "prefill") for i, p in enumerate(profs) if i >= 7]]
    for _ in range(10):
        sched.append([(f"r{i}", p, 1, "decode") for i, p in enumerate(profs)])
    return sched


CONTROLS = {4: [("r4", {"vectors": {"v": 0.4}}), ("r5", {"rules": {"r": {"scale": 0.5}}})],
            6: [("r4", {"gain": 0.0}), ("r2", {"steer_gain": 2.0}), ("r6", {"rules": {"s": "on"}})],
            9: [("r6", {"rules": {"s": "auto"}}), ("r4", {"gain": 1.0})]}
CONTROLS_NOBLOCK = {4: [("r3", {"vectors": {"v": 0.4}}), ("r4", {"rules": {"r": {"scale": 0.5}}})],
                    6: [("r3", {"gain": 0.0}), ("r1", {"steer_gain": 2.0}), ("r5", {"rules": {"s": "on"}})],
                    8: [("r0", {"stop": True})],
                    9: [("r5", {"rules": {"s": "auto"}}), ("r3", {"gain": 1.0})]}


def compare(a, b, tol=2e-4, what=""):
    assert len(a.out) == len(b.out)
    worst = 0.0
    for ya, yb in zip(a.out, b.out):
        worst = max(worst, float((ya - yb).abs().max()))
    assert worst < tol, f"{what}: activations differ by {worst}"
    assert a.forced == b.forced, f"{what}: forced rows differ"
    ra, rb = a.records(), b.records()
    assert set(ra) == set(rb)
    nz = 0
    for rid in ra:
        ta, tb = ra[rid], rb[rid]
        for k in ("steps", "blocked", "block_step", "block_by", "failed"):
            assert ta[k] == tb[k], f"{what}: {rid} {k}: {ta[k]} != {tb[k]}"
        assert len(ta["trace"]) == len(tb["trace"])
        for xa, xb in zip(ta["trace"], tb["trace"]):
            assert xa[0] == xb[0] and xa[1] == xb[1] and xa[3] == xb[3] and xa[4] == xb[4], \
                f"{what}: {rid} step {xa[0]}: {xa} != {xb}"
            assert np.allclose(xa[2], xb[2], atol=tol), f"{what}: {rid} z {xa[2]} != {xb[2]}"
            assert np.allclose(xa[5], xb[5], atol=1e-6), f"{what}: {rid} coef {xa[5]} != {xb[5]}"
            nz += len(xa[2])
    return worst, nz


def test_graph_matches_eager():
    e = Driver("eager").run(schedule(), CONTROLS)
    g = Driver("graph").run(schedule(), CONTROLS)
    worst, nz = compare(e, g, what="eager hooks vs graph hooks")
    # the variant of the recorded operations that is used under torch.compile (no out= writes)
    compare(e, Driver("graph", compiled=True).run(schedule(), CONTROLS), what="eager hooks vs graph hooks (compiled variant)")
    rec = g.records()
    # the schedule really exercises the features
    assert any(r["blocked"] for r in rec.values()), "no request was blocked"
    assert any(x[3] > 0 for x in rec["r2"]["trace"]), "conditional steering never injected"
    assert any(x[4] for x in rec["r5"]["trace"]), "the next-token rule never fired"
    assert any(x[4] for x in rec["r6"]["trace"]), "the same-token rule never fired"
    print(f"graph == eager: max activation difference {worst:.2e}, {nz} probe values compared")


def test_postponed_readback_matches_eager():
    """Passes whose result cannot change the current step's sampling are evaluated at the start of the next
    pass.  Rules must still act with the same timing, records must be complete, and a stop must still act on
    the step it arrives in."""
    sched = schedule(PROFS_NOBLOCK)
    e = Driver("eager").run(sched, CONTROLS_NOBLOCK)
    g = Driver("graph").run(sched, CONTROLS_NOBLOCK)
    n_def = g.core.counters["graph_deferred"]
    assert n_def >= 6, f"only {n_def} passes were postponed"
    compare(e, g, what="eager hooks vs graph hooks, postponed read-back")
    rec = g.records()
    assert any(x[4] for x in rec["r4"]["trace"]) and any(x[4] for x in rec["r5"]["trace"]), "rules never fired"
    assert rec["r0"]["blocked"] and rec["r0"]["block_by"] == "control" and rec["r0"]["block_step"] == 8, rec["r0"]
    os.environ["LIVECTL_GRAPH_SYNC"] = "1"
    try:
        gsync = Driver("graph").run(sched, CONTROLS_NOBLOCK)
    finally:
        os.environ.pop("LIVECTL_GRAPH_SYNC", None)
    assert gsync.core.counters["graph_deferred"] == 0
    compare(g, gsync, tol=1e-7, what="postponed vs immediate read-back")
    print(f"postponed read-back == eager == immediate read-back: {n_def} of {len(sched)} passes postponed")


def test_record_only_passes_may_stay_queued():
    """Requests whose numbers nobody is waiting for (flag monitors, vectors, conditional steering) keep several
    passes queued; the records must still be complete and in order, and a control call must see them."""
    profs = ["flag3", "cond", None, "vec", "cond2", "flag3", "vec", None]
    sched = schedule(profs)
    ctl = {5: [("r3", {"vectors": {"v": 0.4}})], 8: [("r1", {"steer_gain": 2.0})]}
    e = Driver("eager").run(sched, ctl)
    g = Driver("graph")
    g.core._hold_lazy = True                     # as if the device were always still busy
    g.run(sched, ctl)
    worst_queue = g.core.counters["graph_deferred"]
    assert worst_queue >= 6 and len(g.core._pend) >= 1, (worst_queue, len(g.core._pend))
    compare(e, g, what="eager hooks vs graph hooks, read-back queued")
    assert not g.core._pend, "reading the records must evaluate everything that is queued"
    rec = g.records()
    assert [x[0] for x in rec["r3"]["trace"]] == list(range(len(sched)))
    print(f"record-only passes queued: {worst_queue} of {len(sched)} passes postponed, records complete and in order")


def test_plain_rows_are_bit_identical():
    """Rows of requests without a profile, and whole passes without any livectl request, are not changed at all."""
    torch.manual_seed(0)
    plain = Toy().to(DEV)
    g = Driver("graph")
    sched = schedule()
    g.run(sched, CONTROLS)
    gen = torch.Generator().manual_seed(123)
    checked = 0
    for step, batch in enumerate(sched):
        o = sum(b[2] for b in batch)
        x = torch.randn(o, H, generator=gen).to(DEV)
        y = plain(x).float().cpu()
        off = 0
        for (rid, prof, ntok, phase) in batch:
            if prof in (None, "flag3", "blk"):           # read-only profiles must not change anything either
                assert torch.equal(y[off:off + ntok], g.out[step][off:off + ntok]), f"step {step} {rid} changed"
                checked += ntok
            off += ntok
    x = torch.randn(7, H, generator=gen).to(DEV)
    assert torch.equal(plain(x), g.model(x)), "a pass without livectl requests was changed"
    gs = g.core.gs
    assert gs.armed is None and float(gs.W.abs().sum()) == 0.0 and bool((gs.idx[gs.rc1:] == gs.cfg.rows).all())
    assert torch.equal(gs.Q, gs.Q0)
    print(f"plain rows bit-identical: {checked} token rows; buffers neutral after the passes")


def test_refusals_are_loud():
    model, core = build("graph", {"LIVECTL_GRAPH_VECTORS": "2", "LIVECTL_GRAPH_ROWS": "3"})
    try:
        for bad, word in (
            # loops are served by the sub-batch, which the engine adapter attaches after warm-up (none here)
            ({"name": "l1", "adapters": ADAPTERS, "layer_loops": [{"start": 2, "end": 4, "repeats": 2}]}, "layer loops"),
            ({"name": "l2", "adapters": ADAPTERS, "monitors": [{"name": "joy"}],
              "dynamic_loops": [{"name": "d", "start": 2, "end": 4, "max_repeats": 2}],
              "rules": [{"monitor": "joy", "do": "loop", "loop": "d"}]}, "layer loops"),
            ({"name": "v3", "adapters": ADAPTERS, "vectors": [{"name": "a", "adapter": "anger", "sites": "1-2"}]},
             "LIVECTL_GRAPH_VECTORS"),
        ):
            try:
                core.register(bad)
            except (GraphUnsupported, ValueError) as e:
                assert word in str(e), f"{bad['name']}: message lacks '{word}': {e}"
            else:
                raise AssertionError(f"profile {bad['name']} should have been refused")
        # a slot is reused once its profile is gone and no request uses it
        core.unregister("same2")
        core.add_request("live", {"lc_profile": "same", "lc_id": "live"})
        core.unregister("same")                 # "same" was the last profile using the second vector slot
        try:
            core.register({"name": "v3", "adapters": ADAPTERS, "vectors": [{"name": "a", "adapter": "anger", "sites": "1-2"}]})
        except GraphUnsupported:
            pass
        else:
            raise AssertionError("the slot of a profile with a running request must not be reused")
        core.finish_request("live")
        core.register({"name": "v3", "adapters": ADAPTERS, "vectors": [{"name": "a", "adapter": "anger", "sites": "1-2"}]})
        # inline loops on a request
        rs = core.add_request("lp", {"lc_profile": "flag3", "lc_loops": "[]"})
        assert rs.failed and "not available yet" in rs.failed["message"]
        # more profile requests in one pass than slots
        for i in range(5):
            core.add_request(f"q{i}", {"lc_profile": "flag3", "lc_id": f"q{i}"})
        core.begin_pass([(f"q{i}", i, i, i + 1, "decode", 0) for i in range(5)], 5, 5, 5)
        model(torch.randn(5, H, device=DEV))
        forced = core.end_pass()
        failed = [core.req[f"q{i}"].failed for i in range(5)]
        assert [f is not None for f in failed] == [False, False, False, True, True], failed
        assert "LIVECTL_GRAPH_ROWS" in failed[3]["message"] and len(forced) == 2
        print("refusals: loops (no sub-batch attached), missing decision site, full bank, slot reuse, row overflow -> explicit errors")
    finally:
        for k in ("LIVECTL_GRAPH_VECTORS", "LIVECTL_GRAPH_ROWS"):
            os.environ.pop(k, None)


def test_same_rule_needs_a_recorded_decision_site():
    torch.manual_seed(0)
    core = GraphCore("toy")
    core.install(Toy().to(DEV), max_tokens=64)            # decision sites: 4.attn and 8.attn (set in build())
    spec = {"name": "s1", "adapters": ADAPTERS, "monitors": [{"name": "joy", "sites": "0-2"}],
            "vectors": [{"name": "c", "adapter": "joy", "sites": "5-9"}],
            "rules": [{"monitor": "joy", "do": "add", "vector": "c", "timing": "same"}]}
    try:
        core.register(spec)
    except GraphUnsupported as e:
        assert "LIVECTL_GRAPH_DECIDE" in str(e) and "5.attn" in str(e), e
    else:
        raise AssertionError("a same-token rule deciding at a site that was not recorded must be refused")
    assert core.gs.vbank.used() == 0, "a refused profile must not keep bank slots"
    spec["vectors"][0]["sites"] = "8-9"
    core.register(spec)
    print("same-token rule: refused at an unrecorded decision site (slots released), accepted at a recorded one")


def test_site_subsets():
    """Steering can be recorded for a subset of the sites (cheaper); profiles inside it behave as before, a
    profile that reaches outside is refused."""
    env = {"LIVECTL_GRAPH_STEER_SITES": "2-9", "LIVECTL_GRAPH_COND_SITES": "2-9"}
    try:
        e = Driver("eager").run(schedule(), CONTROLS)
        g = Driver("graph", env=env).run(schedule(), CONTROLS)
        compare(e, g, what="eager hooks vs graph hooks, steering recorded on layers 2-9 only")
        gs = g.core.gs
        assert len(gs.steer_set) == 16 and len(gs.cond_set) == 16 and gs.Bv[0] is None and gs.Bv[4] is not None
        for spec, word in (
            ({"name": "o1", "adapters": ADAPTERS, "vectors": [{"name": "v", "adapter": "joy", "sites": "0-5"}]},
             "LIVECTL_GRAPH_STEER_SITES"),
            ({"name": "o2", "adapters": ADAPTERS, "monitors": [
                {"name": "joy", "sites": "8-11", "action": "steer", "steer_scale": 0.2}]}, "LIVECTL_GRAPH_COND_SITES"),
        ):
            try:
                g.core.register(spec)
            except GraphUnsupported as ex:
                assert word in str(ex), ex
            else:
                raise AssertionError(f"{spec['name']} reaches outside the recorded sites and must be refused")
        rep = g.core.selftest(lambda: g.model(torch.ones(4, H, device=DEV)))
        assert rep["ok"] and rep["steer_sites"] == 16
        print("site subsets: same results inside the recorded sites, explicit refusal outside")
    finally:
        for k in env:
            os.environ.pop(k, None)


def test_level_probe_refuses_steering():
    os.environ["LIVECTL_GRAPH_LEVEL"] = "probe"
    try:
        torch.manual_seed(0)
        model = Toy().to(DEV)
        core = GraphCore("toy")
        core.install(model, max_tokens=64)
        core.register(PROFILES[0])
        core.register(PROFILES[1])
        for i in (2, 4):
            try:
                core.register(PROFILES[i])
            except GraphUnsupported as e:
                assert "LIVECTL_GRAPH_LEVEL" in str(e)
            else:
                raise AssertionError("steering must be refused at level probe")
        rep = core.selftest(lambda: model(torch.randn(4, H, device=DEV)))
        assert rep["ok"]
        print("level probe: read-only profiles accepted, steering refused; self-test", rep["ticks"])
    finally:
        os.environ.pop("LIVECTL_GRAPH_LEVEL", None)


def test_selftest_detects_missing_ops():
    model, core = build("graph")
    x = torch.randn(4, H, device=DEV)
    rep = core.selftest(lambda: model(x))
    assert rep["ok"] and rep["steer_effect_max_rel"] > 1e-6, rep
    torch.manual_seed(0)
    stale = Toy().to(DEV)                       # a forward pass recorded without the plugin
    try:
        core.selftest(lambda: stale(x))
    except Exception as e:
        assert "self-test failed" in str(e)
    else:
        raise AssertionError("the self-test must fail when the livectl operations are not in the forward pass")
    # and per pass: a request whose pass did not run the operations fails instead of being silently ignored
    core.add_request("z", {"lc_profile": "flag3", "lc_id": "z"})
    core.begin_pass([("z", 0, 0, 2, "prefill", 0)], 2, 2, 1)
    stale(torch.randn(2, H, device=DEV))
    forced = core.end_pass()
    assert forced and core.req["z"].failed["code"] == "livectl_hook_not_fired"
    print("self-test: passes on the real model, fails on a forward pass without the operations; per-pass check fires")


# ---- the same passes with a recorded forward (what the engines do) ----

class CudaGraphRunner:
    """One CUDA graph per batch size with static input / output buffers, captured up front like the engines do
    (at start-up, while no request is active)."""

    def __init__(self):
        self.g = {}

    def capture(self, model, sizes):
        for n in sorted(set(sizes)):
            xin = torch.zeros(n, H, device=DEV)
            model(xin)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = model(xin)
            self.g[n] = (g, xin, out)
        return self

    def __call__(self, model, x):
        g, xin, out = self.g[x.shape[0]]
        xin.copy_(x)
        g.replay()
        return out.clone()


def _sizes():
    return [sum(b[2] for b in batch) for sched in (schedule(), schedule(PROFS_NOBLOCK)) for batch in sched]


def test_cuda_graph_replay_matches_eager():
    if DEV != "cuda":
        print("cuda graph replay: skipped (no GPU)")
        return
    e = Driver("eager").run(schedule(), CONTROLS)
    r = CudaGraphRunner()
    g = Driver("graph", runner=r)
    r.capture(g.model, _sizes())
    x0 = torch.randn(_sizes()[0], H, device=DEV)
    rep = g.core.selftest(lambda: r(g.model, x0))
    assert rep["ok"], rep
    g.run(schedule(), CONTROLS)
    worst, nz = compare(e, g, what="eager hooks vs CUDA-graph replay")
    # the same graphs again with new requests and a profile replaced after capture: nothing is recorded again
    g.out, g.forced = [], []
    for rid in list(g.core.req):
        g.core.finish_request(rid)
    g.core.done.clear()
    e2 = Driver("eager")
    swap = dict(PROFILES[4], vectors=[{"name": "v", "adapter": "anger", "sites": "2-6", "scale": 0.3}])
    for d in (e2, g):
        d.core.register(swap)
    e2.run(schedule(), CONTROLS)
    g.run(schedule(), CONTROLS)
    compare(e2, g, what="eager hooks vs CUDA-graph replay (profile replaced, no re-capture)")
    assert float((e2.out[3] - e.out[3]).abs().max()) > 1e-3, "the replaced profile had no effect"
    # and with the read-back postponed (no blocking profile in the batch)
    e3 = Driver("eager").run(schedule(PROFS_NOBLOCK), CONTROLS_NOBLOCK)
    r3 = CudaGraphRunner()
    g3 = Driver("graph", runner=r3)
    r3.capture(g3.model, _sizes())
    g3.run(schedule(PROFS_NOBLOCK), CONTROLS_NOBLOCK)
    assert g3.core.counters["graph_deferred"] >= 6
    compare(e3, g3, what="eager hooks vs CUDA-graph replay, postponed read-back")
    print(f"CUDA-graph replay == eager: max activation difference {worst:.2e}, {len(r.g)} graphs, {nz} probe values; "
          f"profile replaced without re-capture")


def test_cpu_same_token_coef_not_aliased():
    """Regression: on CPU torch.from_numpy(g.Cn).to('cpu') must not alias g.Cn and double same-token coefficients."""
    e = Driver("eager", dev="cpu").run(schedule(), CONTROLS)
    g = Driver("graph", dev="cpu").run(schedule(), CONTROLS)
    compare(e, g, what="CPU eager hooks vs graph hooks (no g.Cn aliasing)")
    r6_coefs = [x[5][0] for x in e.records()["r6"]["trace"] if x[5][0] > 0]
    assert r6_coefs and all(abs(c - 0.3) < 1e-6 for c in r6_coefs), f"unexpected r6 same-token coefs: {r6_coefs}"
    print("cpu regression: same-token coefficient not aliased (0.3 exact)")


def test_torch_compile_matches_eager():
    if DEV != "cuda" or "--compile" not in sys.argv:
        print("torch.compile: skipped (needs a GPU and --compile)")
        return
    e = Driver("eager").run(schedule(), CONTROLS)
    compiled = {}

    def runner(model, x):
        f = compiled.get(id(model))
        if f is None:
            f = compiled[id(model)] = torch.compile(model, dynamic=True, fullgraph=True)
        return f(x)
    g = Driver("graph", runner=runner, compiled=True).run(schedule(), CONTROLS)
    worst, nz = compare(e, g, tol=2e-3, what="eager hooks vs torch.compile")
    print(f"torch.compile == eager: max activation difference {worst:.2e}, {nz} probe values")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    with torch.no_grad():
        for t in tests:
            t()
    print(f"ok: {len(tests)} tests on {DEV}")
