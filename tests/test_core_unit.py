#!/usr/bin/env python3
# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
Engine-free tests of the loop executor (CPU, float64, a toy transformer with a real KV cache).

The toy model mimics what matters in the engines: a flat [tokens, H] batch holding several requests, a KV cache
per layer addressed by slots, and two "KV-shared" layers that read the cache of an earlier layer (as in Gemma 4).

The reference is written independently of the executor: it walks mlxcel's flat visit schedule
(`expand_layer_loops`) with one fresh KV cache per visit and applies mlxcel's between-pass operations
(`PseudoMhcState::after_visit`).  The executor must reproduce it

  * when the whole sequence is processed in one step and when it is decoded token by token,
  * alone and inside a batch with other requests (which must stay bit-identical),

for plain repeats, Birkhoff / anchor mixing, sharpening, several blocks, and blocks covering the shared-KV layers.

  python test_core_unit.py        (or: pytest test_core_unit.py)
"""
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
from livectl_core.core import Core  # noqa: E402
from livectl_core.loops import expand_schedule, mix_weights, normalize_loops, sharpen_delta  # noqa: E402

H, N, SLOTS = 12, 8, 256
OWNER = {6: 3, 7: 4}                 # layers 6 and 7 read the KV cache of layers 3 and 4
torch.manual_seed(0)
DT = torch.float64


class Cache:
    def __init__(self):
        self.k = torch.zeros(SLOTS, H, dtype=DT)
        self.v = torch.zeros(SLOTS, H, dtype=DT)


class Attn(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(H, H, bias=False, dtype=DT) for _ in range(4))
        self.shared = shared
        self.kv_cache = None

    def forward(self, x, meta):
        q = self.q(x)
        c = self.kv_cache
        if not self.shared:                       # write this step's keys / values, then read
            c.k[meta["slot"]] = self.k(x)
            c.v[meta["slot"]] = self.v(x)
        out = torch.zeros_like(x)
        for t, vis in enumerate(meta["visible"]):
            w = torch.softmax(c.k[vis] @ q[t] / H ** 0.5, 0)
            out[t] = w @ c.v[vis]
        return self.o(out)


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(H, dtype=DT) + 0.5)

    def forward(self, x):
        return x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * self.weight


class Layer(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.attn = Attn(i in OWNER)
        self.input_layernorm, self.post_attention_layernorm = Norm(), Norm()
        self.pre_feedforward_layernorm, self.post_feedforward_layernorm = Norm(), Norm()
        self.mlp = nn.Sequential(nn.Linear(H, 2 * H, dtype=DT), nn.Tanh(), nn.Linear(2 * H, H, dtype=DT))

    def forward(self, x, meta):
        h = x + self.post_attention_layernorm(self.self_attn.attn(self.input_layernorm(x), meta))
        return h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, H, dtype=DT)
        self.layers = nn.ModuleList([Layer(i) for i in range(N)])
        self.caches = [Cache() for _ in range(N)]
        for i, l in enumerate(self.layers):
            l.self_attn.attn.kv_cache = self.caches[OWNER.get(i, i)]

    def forward(self, toks, meta):
        x = self.emb(toks)
        for l in self.layers:
            x = l(x, meta)
        return x


class ToyAdapter:
    def __init__(self, model):
        self.layers = list(model.layers)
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
        return 2 * SLOTS * H * 8

    def alloc(self, L):
        return Cache()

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


def reference(model, toks, blocks):
    """One request, whole sequence in one step, mlxcel semantics: flat visit schedule, one cache per visit."""
    sched = expand_schedule(blocks, N)
    T = len(toks)
    meta = {"slot": torch.arange(T), "visible": [torch.arange(t + 1) for t in range(T)]}
    after = {}                                     # visit index -> [(kind, block, last pass?)]
    v = 0
    cur = 0
    for b in blocks:
        v += b["start"] - cur
        w = b["end"] - b["start"]
        if b["sharpen_eps"] is not None and v > 0:
            after.setdefault(v - 1, []).append(("entry", b, False))
        for rep in range(b["repeats"]):
            ex = v + w - 1
            if rep == 0:
                after.setdefault(ex, []).append(("exit1", b, False))
            elif b["mhc_beta"] is not None:
                after.setdefault(ex, []).append(("mix", b, rep + 1 == b["repeats"]))
            v += w
        cur = b["end"]
    x = model.emb(torch.tensor(toks))
    caches, latest, st = {}, {}, {}
    for vi, L in enumerate(sched):
        layer = model.layers[L]
        own = OWNER.get(L, L)
        if own == L:
            caches[vi] = Cache()
            latest[L] = caches[vi]
            layer.self_attn.attn.kv_cache = caches[vi]
        else:
            layer.self_attn.attn.kv_cache = latest[own]
        x = layer(x, meta)
        for kind, b, last in after.get(vi, ()):
            s = st.setdefault(id(b), {})
            if kind == "entry":
                s["entry"] = x.clone()
            elif kind == "exit1":
                if b["sharpen_eps"] is not None:
                    x = (s["entry"] + sharpen_delta(x - s["entry"], b["sharpen_eps"], b["sharpen_gain"])) \
                        if "entry" in s else sharpen_delta(x, b["sharpen_eps"], b["sharpen_gain"])
                if b["mhc_beta"] is not None and b["repeats"] > 1:
                    s["anchor"] = x.clone()
            else:
                wa, wr = mix_weights(b["mhc_beta"], x)       # float32-rounded (1 - beta, beta), as in mlxcel
                out = s["anchor"] * wa + x * wr
                if not last and b["mhc_mode"] == "birkhoff":
                    s["anchor"] = s["anchor"] * wr + x * wa
                x = out
    for i, l in enumerate(model.layers):
        l.self_attn.attn.kv_cache = model.caches[OWNER.get(i, i)]
    return x


class Harness:
    """Plays the engine: builds flat batches, assigns KV slots, calls the Core around each forward pass."""

    def __init__(self, weights=None):
        self.model = Toy().eval()
        if weights is not None:
            self.model.load_state_dict(weights)
        self.core = Core("toy")
        self.core.install(self.model, ToyAdapter(self.model))
        self.next_slot = 0
        self.reqs = {}

    def add(self, key, toks, loops=None):
        self.reqs[key] = {"toks": list(toks), "base": self.next_slot, "done": 0}
        self.next_slot += len(toks) + 2
        if loops is not None:
            self.core.add_request(key, {"lc_loops": loops})

    def step(self, plan):
        """plan: [(key, number of new tokens)] -> {key: hidden state of the new tokens}"""
        toks, slot, vis, rows, o = [], [], [], [], 0
        for b, (key, n) in enumerate(plan):
            r = self.reqs[key]
            for j in range(r["done"], r["done"] + n):
                toks.append(r["toks"][j])
                slot.append(r["base"] + j)
                vis.append(torch.arange(r["base"], r["base"] + j + 1))
            rows.append((key, b, o, o + n, "prefill" if r["done"] == 0 else "decode", 0))
            o += n
        self.core.begin_pass(rows, o, o, len(plan))
        with torch.no_grad():
            x = self.model(torch.tensor(toks), {"slot": torch.tensor(slot), "visible": vis})
        self.core.end_pass()
        out, o = {}, 0
        for key, n in plan:
            out[key] = x[o:o + n]
            self.reqs[key]["done"] += n
            o += n
        return out


SPECS = {
    "plain": [{"start": 2, "end": 4, "repeats": 2}],
    "three": [{"start": 1, "end": 3, "repeats": 3}],
    "birkhoff": [{"start": 1, "end": 4, "repeats": 3, "mhc_beta": 0.35}],
    "anchor": [{"start": 1, "end": 4, "repeats": 3, "mhc_beta": 0.35, "mhc_mode": "anchor"}],
    "sharpen1": [{"start": 2, "end": 4, "repeats": 1, "sharpen_eps": 0.35, "sharpen_gain": 1.0}],
    "sharpen2": [{"start": 2, "end": 4, "repeats": 2, "sharpen_eps": 0.2, "sharpen_gain": 1.2}],
    "sharpen_from0": [{"start": 0, "end": 2, "repeats": 2, "sharpen_eps": 0.2}],
    "kv_owner_in_block": [{"start": 2, "end": 5, "repeats": 2}],
    "kv_owner_and_readers": [{"start": 3, "end": 7, "repeats": 2, "mhc_beta": 0.5}],
    "kv_readers_only": [{"start": 6, "end": 8, "repeats": 3}],
    "two_blocks": [{"start": 0, "end": 2, "repeats": 2}, {"start": 3, "end": 5, "repeats": 2, "mhc_beta": 0.25},
                   {"start": 6, "end": 8, "repeats": 2}],
}
TOKS = [3, 7, 11, 2, 19, 23, 5, 31, 8]


def close(a, b):
    return torch.allclose(a, b, rtol=0, atol=1e-9)


def test_schedule_matches_mlxcel_examples():
    b, _ = normalize_loops([{"start": 10, "end": 14, "repeats": 3}], 32)
    s = expand_schedule(b, 32)
    assert len(s) == 40 and s[13] == 13 and s[14] == 10 and s[17] == 13 and s[21] == 13 and s[22] == 14
    b, dropped = normalize_loops([{"start": 4, "end": 8}, {"start": 6, "end": 10, "repeats": 2},
                                  {"start": 9, "end": 9, "repeats": 5}, {"start": 30, "end": 99, "repeats": 2}], 32)
    assert [(x["start"], x["end"], x["repeats"]) for x in b] == [(4, 8, 2), (30, 32, 2)] and len(dropped) == 2
    try:
        normalize_loops([{"start": 0, "end": 12, "repeats": 8}], 12)
        raise AssertionError("an over-long schedule must be rejected")
    except ValueError:
        pass


def test_one_shot_and_incremental_match_reference():
    for name, raw in SPECS.items():
        blocks, _ = normalize_loops(raw, N)
        h = Harness()
        with torch.no_grad():
            ref = reference(h.model, TOKS, blocks)
        h.add("a", TOKS, raw)
        one = h.step([("a", len(TOKS))])["a"]
        assert close(one, ref), f"{name}: one-shot differs from the reference by {(one - ref).abs().max():.3e}"
        h.add("b", TOKS, raw)
        got = [h.step([("b", 4)])["b"]] + [h.step([("b", 1)])["b"] for _ in range(len(TOKS) - 4)]
        inc = torch.cat(got)
        assert close(inc, ref), f"{name}: incremental decoding differs by {(inc - ref).abs().max():.3e}"


def test_batch_isolation_and_mixed_schedules():
    names = ["kv_owner_and_readers", None, "birkhoff", "two_blocks", None, "kv_readers_only", "sharpen2"]
    toks = [TOKS, TOKS[::-1], TOKS[2:] + [4, 4], TOKS, [9, 9, 1, 2, 3, 4, 5, 6, 7], TOKS[1:] + [40], TOKS]
    h = Harness()
    plain = Harness(h.model.state_dict())
    refs = []
    with torch.no_grad():
        for nme, tk in zip(names, toks):
            blocks, _ = normalize_loops(SPECS[nme], N) if nme else ([], [])
            refs.append(reference(h.model, tk, blocks))
    for i, (nme, tk) in enumerate(zip(names, toks)):
        h.add(i, tk, SPECS[nme] if nme else None)
        plain.add(i, tk, None)
    outs = [[] for _ in names]
    plain_outs = [[] for _ in names]
    for n in [3] + [1] * (len(TOKS) - 3):
        plan = [(i, n) for i in range(len(names))]
        res = h.step(plan)
        plain_res = plain.step(plan)
        for i in range(len(names)):
            outs[i].append(res[i])
            plain_outs[i].append(plain_res[i])
    for i, nme in enumerate(names):
        got = torch.cat(outs[i])
        if nme is None:
            plain_got = torch.cat(plain_outs[i])
            assert torch.equal(got, plain_got), (
                f"row {i} (no loop) is not bit-identical to an all-unlooped batch of the same shape"
            )
            assert close(got, refs[i]), f"row {i} (no loop) differs from 1-row reference by {(got - refs[i]).abs().max():.3e}"
        else:
            assert close(got, refs[i]), f"row {i} ({nme}) differs in a mixed batch by {(got - refs[i]).abs().max():.3e}"
    assert h.core.loop.counters["multi_version_calls"] > 0      # the shared-KV readers ran once per cache version


def test_shared_cache_port_is_wrong():
    """The naive port (all visits share one cache) is not consistent between one-shot and incremental runs."""
    raw = SPECS["plain"]
    blocks, _ = normalize_loops(raw, N)
    h = Harness()
    h.core.loop.shared_kv = True
    with torch.no_grad():
        ref = reference(h.model, TOKS, blocks)
    h.add("b", TOKS, raw)
    inc = torch.cat([h.step([("b", 4)])["b"]] + [h.step([("b", 1)])["b"] for _ in range(len(TOKS) - 4)])
    assert not close(inc, ref)


def test_engine_compat_check_fails_loudly():
    from livectl_core import compat
    ok = compat.Sym("json:dumps", ("obj",))
    assert compat.check("X", "1.2.3", ("1.2.0", "1.3.0"), [ok])["in_tested_range"]
    for version, syms, env in (("1.3.0", [ok], None),                                  # outside the tested range
                               ("1.2.3", [compat.Sym("json:no_such_function")], None),     # symbol gone
                               ("1.2.3", [compat.Sym("json:dumps", ("no_such_parameter",))], None),
                               ("1.2.3", [compat.Sym("json:no_such_function")], "1")):     # the override never hides it
        if env:
            os.environ["LIVECTL_ALLOW_UNTESTED"] = env
        try:
            compat.check("X", version, ("1.2.0", "1.3.0"), syms)
            raise AssertionError("an incompatible engine must be rejected")
        except compat.IncompatibleEngine:
            pass
        finally:
            os.environ.pop("LIVECTL_ALLOW_UNTESTED", None)
    os.environ["LIVECTL_ALLOW_UNTESTED"] = "1"                                         # untested version, all symbols fine
    try:
        assert not compat.check("X", "1.3.0", ("1.2.0", "1.3.0"), [ok])["in_tested_range"]
    finally:
        os.environ.pop("LIVECTL_ALLOW_UNTESTED", None)


def test_selftest_detects_dead_hooks():
    """If the engine does not run the Python modules (compiled graph), the self-test must fail."""
    from livectl_core.core import SelfTestError
    h = Harness()
    meta = {"slot": torch.arange(3), "visible": [torch.arange(t + 1) for t in range(3)]}

    def run():
        with torch.no_grad():
            h.model(torch.tensor([1, 2, 3]), meta)
    rep = h.core.selftest(run)
    assert rep["ok"] and rep["loop_replay_calls"] == 2
    try:
        h.core.selftest(lambda: None)              # a forward pass that never reaches the hooks
        raise AssertionError("dead hooks must fail the self-test")
    except SelfTestError:
        pass


def test_virtual_model_middleware_rewrites_and_guards_errors():
    """VirtualModelMiddleware rewrites OpenAI POST bodies, appends to 200 /v1/models, and leaves 401 untouched."""
    import asyncio
    import json
    from livectl_core.http import VIRTUAL, VirtualModelMiddleware, _vm_check
    VIRTUAL.clear()
    try:
        VIRTUAL["writer-calm"] = _vm_check({"name": "writer-calm", "model": "my-lora",
                                            "profile": "calm_steer", "defaults": {"temperature": 0.7}})

        async def app(scope, receive, send):
            if scope["method"] == "POST":
                msg = await receive()
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": msg["body"], "more_body": False})
                return
            st = 401 if scope.get("query_string") == b"unauth" else 200
            body = {"detail": "Unauthorized"} if st == 401 else {"object": "list", "data": [{"id": "base", "created": 9}]}
            await send({"type": "http.response.start", "status": st, "headers": []})
            await send({"type": "http.response.body", "body": json.dumps(body).encode(), "more_body": False})

        mw = VirtualModelMiddleware(app, "vllm")

        async def call(method, path, payload=None, qs=b""):
            out = []
            sent = False

            async def recv():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": json.dumps(payload).encode() if payload else b"", "more_body": False}
                return {"type": "http.disconnect"}
            await mw({"type": "http", "method": method, "path": path, "query_string": qs, "headers": []},
                     recv, lambda m: out.append(m) or asyncio.sleep(0))
            return out[0]["status"], json.loads(out[1]["body"])

        st, rewritten = asyncio.run(call("POST", "/v1/chat/completions", {"model": "writer-calm", "messages": []}))
        assert st == 200 and rewritten["model"] == "my-lora" and rewritten["temperature"] == 0.7
        assert rewritten["vllm_xargs"]["lc_profile"] == "calm_steer"
        st200, ok_models = asyncio.run(call("GET", "/v1/models"))
        assert st200 == 200 and [m["id"] for m in ok_models["data"]] == ["base", "writer-calm"]
        st401, err_models = asyncio.run(call("GET", "/v1/models", qs=b"unauth"))
        assert st401 == 401 and "data" not in err_models and err_models == {"detail": "Unauthorized"}
    finally:
        VIRTUAL.clear()


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
