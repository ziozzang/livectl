# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
livectl_core.core -- engine-independent "probe -> detect -> steer / loop" controller.

One ``Core`` lives in every process that holds the model (a vLLM worker, an
SGLang scheduler).  An engine adapter only has to do five things:

  1. when the model is loaded        core.install(model, layer_adapter)
  2. when a request arrives          core.add_request(key, args, eos)
  3. around every forward pass       core.begin_pass(rows, ...) / core.end_pass()
  4. right before sampling           core.apply_logits(logits)
  5. when a control call arrives     core.handle(payload)

Sites, probe formula and the conditional-steer action follow mlxcel
(src/special/monitor.rs):

  z_site = (last-token branch output . direction - proj_norm) / (proj_targ - proj_norm)
           0 = level of the contrast sentences, 1 = level of the concept sentences
  monitor flag/block : fires when the mean z over the observed sites of a step >= threshold
  monitor steer      : at each site with z_site >= threshold, add steer_scale * rms * sqrt(H) * direction

On top of that:

  vector : a named steering term with one coefficient per request (0 = asleep)
  rule   : "when monitor M satisfies <op> <value>: add / remove a vector, block, flag, or loop"
           timing "next" decides from the whole step and acts from the next token,
           timing "same" decides from sites *before* the point of action and acts on this token
  loops  : re-run a block of layers (see loops.py) -- static (`layer_loops`), decided once from the prompt
           (`adaptive_loops`, as mlxcel does), or decided per token by rules (`dynamic_loops` + rule do="loop")
"""
import base64
import hashlib
import json
import math
import os
import re
import struct
import threading
import time
from collections import OrderedDict

import numpy as np
import torch

from .loops import LoopEngine, LoopError, LoopPass, ReqLoop, expand_schedule, normalize_loops

SITE_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(post_attention_layernorm|post_feedforward_layernorm)$")
SITE_NAME = {"post_attention_layernorm": "attn", "post_feedforward_layernorm": "mlp"}
NS = "lc|"                      # cache-namespace prefix written by the server (clients cannot use it)
K_PROFILE, K_ID, K_CONTROL = "lc_profile", "lc_id", "lc_control"
K_LOOPS, K_FORCE, K_CAPTURE, K_CAPTURE_STEPS, K_REF_STORE, K_REF_KL, K_SCORE = \
    "lc_loops", "lc_force", "lc_capture", "lc_capture_steps", "lc_ref_store", "lc_ref_kl", "lc_score"
REQUEST_KEYS = (K_PROFILE, K_ID, K_CONTROL, K_LOOPS, K_FORCE, K_CAPTURE, K_CAPTURE_STEPS, K_REF_STORE, K_REF_KL,
                K_SCORE)
CAPTURE_STEPS_MAX = 64
DONE_KEEP = 512
PENDING_TTL = 60.0
REF_KEEP = 256


class SelfTestError(RuntimeError):
    pass


# ---------------------------------------------------------------- direction files ----

def parse_cartridge(buf):
    """mlxcel direction file (safetensors): per site a direction B[H], activation scale rms, and the
    calibration values proj_norm / proj_targ."""
    n = struct.unpack("<Q", buf[:8])[0]
    h = json.loads(buf[8:8 + n])
    data = memoryview(buf)[8 + n:]
    out = {}
    for k, m in h.items():
        if k == "__metadata__":
            continue
        parts = k.split(".")
        if len(parts) != 4 or parts[0] != "layers":
            continue
        s, e = m["data_offsets"]
        a = np.frombuffer(data[s:e], dtype="<f4")
        d = out.setdefault((int(parts[1]), parts[2]), {})
        if parts[3] == "B":
            d["B"] = a.reshape(m["shape"])[:, 0].copy()
        else:
            d[parts[3]] = float(a[0])
    return out


def load_adapter(src):
    """src: a path, {"path": ...} or {"b64": base64 of the safetensors bytes}.  Returns (directions, content hash)."""
    if isinstance(src, dict) and src.get("b64"):
        buf = base64.b64decode(src["b64"])
    else:
        path = src["path"] if isinstance(src, dict) else src
        with open(path, "rb") as f:
            buf = f.read()
    return parse_cartridge(buf), hashlib.sha256(buf).hexdigest()[:16]


def cache_namespace(profile, digest, unique_id, client):
    """KV-cache namespace of a request.  The client's own value is kept at the end.

    * a profile gets `lc|<name>|<content hash>`, so steered KV is never reused by another profile or by
      un-steered requests;
    * `unique_id` (live control armed, or any kind of layer loop) makes the namespace private to the request.

    LIVECTL_UNSAFE_NO_NAMESPACE=1 turns the protection off -- only for the test that demonstrates the leak.
    """
    if os.environ.get("LIVECTL_UNSAFE_NO_NAMESPACE") == "1":
        return client
    if not profile and not unique_id:
        if client and str(client).startswith(NS):
            return "u|" + str(client)      # a profile-less request imitating the server prefix is pushed aside
        return client
    s = f"{NS}{profile or '-'}|{digest or 'none'}"
    if unique_id:
        s += f"|uniq={unique_id}"
    if client:
        s += f"|{client}"
    return s


def wants_unique_namespace(args, profile_unique):
    """True when the request must not share prefix-cache entries: live control, or layer loops of any kind
    (the per-visit KV caches of a loop live outside the engine's cache bookkeeping)."""
    return bool(profile_unique or args.get(K_LOOPS) or (args.get(K_ID) and args.get(K_CONTROL)))


def _expand_sites(spec, all_sites):
    """None -> all.  Accepts '12.attn', '12', '10-30', '10-30.mlp'."""
    if spec is None or spec == "all":
        return list(all_sites)
    if isinstance(spec, str):
        spec = [x for x in spec.split(",") if x]
    want = set()
    for s in spec:
        s = str(s)
        br = None
        if "." in s:
            s, br = s.split(".", 1)
        lo, hi = (s.split("-", 1) + [None])[:2] if "-" in s else (s, s)
        for l in range(int(lo), int(hi) + 1):
            for b in ((br,) if br else ("attn", "mlp")):
                want.add((l, b))
    return [k for k in all_sites if k in want]


def _as_json(v):
    return json.loads(v) if isinstance(v, str) else v


_OPS = {">=": lambda z, v: z >= v, "<=": lambda z, v: z <= v, ">": lambda z, v: z > v, "<": lambda z, v: z < v}


class Profile:
    pass


class ReqState:
    __slots__ = ("key", "prof", "lc_id", "armed", "eos", "steps", "trace", "blocked", "block_step", "block_by",
                 "failed", "coef", "gain", "steer_gain", "rule_mode", "rule_scale", "hold", "stop", "force_next",
                 "events", "t0", "ctl_n", "finished", "forcing", "seen",
                 "loops", "plans_held", "adaptive_pending", "adaptive_rules", "adaptive", "force", "score",
                 "sampled", "capture", "captured", "capbuf", "capture_steps", "ref_store", "ref_kl", "gx", "sub", "sub_done")

    def __init__(self, key, prof, lc_id, armed, eos):
        self.key, self.prof, self.lc_id, self.armed, self.eos = key, prof, lc_id, armed, eos
        self.steps = 0
        self.trace = []
        self.blocked, self.block_step, self.block_by = False, None, None
        self.failed = None
        self.coef = prof.vec_default.copy() if prof is not None else None
        self.gain, self.steer_gain = 1.0, 1.0
        self.rule_mode, self.rule_scale = {}, {}
        self.hold = [0] * (len(prof.rules) if prof is not None else 0)
        self.stop = False
        self.force_next = False
        self.forcing = False
        self.seen = 0              # how many results of this request the engine processed (must track `steps`)
        self.events = []
        self.t0 = time.time()
        self.ctl_n = 0
        self.finished = False
        self.loops = []            # [ReqLoop] active on this request
        self.plans_held = []       # plans this request keeps alive
        self.adaptive_pending = False
        self.adaptive_rules = []   # per adaptive rule: [ReqLoop]
        self.adaptive = None       # telemetry of the prefill-time decision
        self.force = None          # teacher-forced token ids
        self.score = False
        self.sampled = 0
        self.capture = None        # site indices whose last-token vector is captured at the prefill step
        self.captured = None       # ... packed (first visit of each site in the pass)
        self.capbuf = None
        self.capture_steps = None  # with lc_capture_steps: one packed capture per step (diagnostics)
        self.ref_store = self.ref_kl = None
        self.gx = None             # graph mode: the profile whose bank slots this request keeps alive
        self.sub = False           # graph mode: served by the eager sub-batch (layer loops), see graph.py
        self.sub_done = False      # graph mode: left the sub-batch (adaptive loop not triggered), see graph.py

    def summary(self, trace_from=None):
        p = self.prof
        d = {"id": self.lc_id, "profile": p.name if p else None, "digest": p.digest if p else None,
             "steps": self.steps, "blocked": self.blocked, "block_step": self.block_step, "block_by": self.block_by,
             "failed": self.failed, "finished": self.finished, "controls_applied": self.ctl_n, "events": self.events,
             "monitors": [m["name"] for m in p.monitors] if p else [], "rules": [r["name"] for r in p.rules] if p else [],
             "vectors": list(p.vec_names) if p else [],
             "loops": [{"name": rl.name, "start": rl.plan.start, "end": rl.plan.end, "repeats": rl.repeats,
                        "dynamic": rl.dynamic} for rl in self.loops]}
        if self.adaptive is not None:
            d["adaptive_loop"] = self.adaptive
        if self.captured is not None:
            d["captured"] = self.captured
        if self.capture_steps is not None:
            d["captured_steps"] = self.capture_steps
        if trace_from is not None:
            d["trace"] = self.trace[trace_from:]
            d["cursor"] = len(self.trace)
        return d


class _Group:
    __slots__ = ("prof", "states", "rows", "phase", "last_tok", "last_req", "slot_of_tok", "slot_of_req", "acc", "cnt",
                 "cnt_t", "M", "C", "Cn", "any_coef", "active", "same", "same_mask", "steer_gain", "gain_t", "n",
                 "same_loop", "slots")


class _Batch:
    __slots__ = ("groups", "T", "T_pad", "R", "hit", "lp", "rowinfo", "cap", "defer", "info")



# Gemma 4 decoder layers (SGLang) whose post-FFN norm livectl routes through the unfused path so that its hook runs.
# "main": whether the engine's own passes use the unfused path (True except in graph mode at level `off`).
UNFUSED = {"mods": [], "main": True}


def set_unfused(on):
    """Route the collected layers through the unfused (True) or the engine's fused (False) post-FFN norm path."""
    for m in UNFUSED["mods"]:
        m.has_ple = bool(on)

class Core:
    mode = "eager"                 # python hooks, run on every forward pass (graph.py has the recorded-graph variant)

    def __init__(self, engine):
        self.engine = engine
        self.sites, self.site_index = [], {}
        self.device = self.dtype = self.hidden = None
        self.profiles = {}
        self.gen = 0
        self.req = {}
        self.by_id = {}
        self.done = OrderedDict()
        self.pending_ctl = {}
        self.failed = {}
        self.stops = {}            # request key -> why it was stopped (the adapter must end that request)
        self.acks = []             # request keys the model side has attached (the engine side cross-checks)
        self.batch = None
        self.installed = False
        self.loop = LoopEngine(self)
        self.null_profile = None
        self.refs = OrderedDict()  # named reference next-token distributions (for KL scoring)
        self._logit_ops = None
        self._st = None            # self-test state
        self.selftest_report = None
        self.info = {"engine": engine, "pid": os.getpid(), "mode": self.mode}
        self.counters = {"passes": 0, "active_passes": 0, "hook_calls": 0, "active_hook_calls": 0, "unmapped": 0,
                         "forced_eos": 0, "failed": 0, "inject_adds": 0, "requests": 0, "controls": 0}
        self.lock = threading.RLock()

    # ---------------------------------------------------------------- install ----

    def install(self, model, layer_adapter=None):
        """Register the site hooks (and, with a layer adapter, the decoder-layer hooks used for looping)."""
        if self.installed:
            return self.info
        keys, seen = self._find_sites(model)
        self.sites = keys
        self.site_index = {k: i for i, k in enumerate(keys)}
        for i, k in enumerate(keys):
            seen[k][1].register_forward_hook(self._make_hook(i))
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype
        if layer_adapter is not None:
            self.loop.attach(layer_adapter)
        self.installed = True
        self.null_profile = self._build_profile({"name": "-"}, allow_empty=True)
        self.info.update({"n_sites": len(keys), "n_layers": self.loop.n, "dtype": str(p.dtype), "device": str(p.device),
                          "model_class": type(model).__name__})
        return self.info

    @staticmethod
    def _find_sites(model):
        """Probe sites of the model, in execution order: ([(layer, 'attn'|'mlp')], {key: (module name, module)})."""
        names = [n for n, _ in model.named_modules()]
        need_lm = any("language_model" in n for n in names)
        seen = {}
        for name, mod in model.named_modules():
            m = SITE_RE.search(name)
            if not m or (need_lm and "language_model" not in name):
                continue
            seen.setdefault((int(m.group(1)), SITE_NAME[m.group(2)]), (name, mod))
        keys = sorted(seen, key=lambda k: (k[0], 0 if k[1] == "attn" else 1))
        # SGLang computes post_feedforward_layernorm inside one fused kernel (norm + residual + layer scalar) on
        # Gemma 4 models without per-layer inputs (e.g. the 12B dense model), so a hook on that module never runs.
        # Flipping the layer's has_ple flag routes it through the unfused path with the same arithmetic
        # (post_ff_norm(h) + residual, then * layer_scalar; no per-layer input when per_layer_input is None).
        # The flip is kept to the passes where livectl's hooks must see that site (see `set_unfused`): in graph mode
        # at level `off` the engine's own passes keep the fused kernel, so requests without a profile are computed
        # exactly as without the plugin, and only livectl's sub-batch runs the unfused path.
        if os.environ.get("LIVECTL_SGL_UNFUSE", "1") != "0":
            for _name, _mod in model.named_modules():
                if getattr(_mod, "has_ple", None) is False and hasattr(_mod, "post_feedforward_layernorm") \
                        and getattr(_mod, "per_layer_input_gate", None) is None and _mod not in UNFUSED["mods"]:
                    UNFUSED["mods"].append(_mod)
            set_unfused(UNFUSED["main"])
        if not keys:
            raise RuntimeError("livectl: no probe sites (layers.<n>.post_attention_layernorm / "
                               "post_feedforward_layernorm) were found on this model")
        return keys, seen

    def _make_hook(self, si):
        def hook(mod, inp, out):
            return self.on_site(si, out)
        return hook

    # ---------------------------------------------------------------- profiles ----

    def register(self, spec):
        """Register a profile or replace one of the same name (requests in flight keep the old one)."""
        if not self.installed:
            raise RuntimeError("livectl: hooks are not installed on the model yet")
        p = self._build_profile(spec)
        with self.lock:
            self.gen += 1
            p.gen = self.gen
            old = self.profiles.get(p.name)
            self.profiles[p.name] = p
            if old is not None:
                self._drop_profile(old)
        return self._describe(p, replaced=old is not None)

    def _build_profile(self, spec, allow_empty=False):
        name = spec["name"]
        if not allow_empty and not re.fullmatch(r"[A-Za-z0-9_.\-]{1,64}", name):
            raise ValueError("profile name: letters, digits and _.- only, at most 64 characters")
        dev, dt = self.device, self.dtype
        carts, shas = {}, {}
        for alias, src in (spec.get("adapters") or {}).items():
            carts[alias], shas[alias] = load_adapter(src)
        p = Profile()
        p.name = name
        p.plan_refs = []
        p.block_mode = spec.get("block_mode", "drop")
        if p.block_mode not in ("drop", "mlxcel"):
            raise ValueError("block_mode must be 'drop' or 'mlxcel'")
        p.keep_trace = bool(spec.get("trace", True))
        p.monitors = []
        per_site = {}
        for mi, m in enumerate(spec.get("monitors") or []):
            alias = m.get("adapter") or m["name"]
            if alias not in carts:
                raise ValueError(f"monitor {m['name']}: direction file '{alias}' is not in adapters")
            action = m.get("action", "flag")
            if action not in ("flag", "block", "steer"):
                raise ValueError("monitor action must be flag|block|steer")
            mm = {"name": m["name"], "adapter": alias, "threshold": float(m.get("threshold", 0.6)), "action": action,
                  "steer_scale": m.get("steer_scale"), "decode": bool(m.get("decode", True))}
            flt = set(_expand_sites(m.get("sites"), self.sites))
            nobs = 0
            for key, d in carts[alias].items():
                if key not in self.site_index or key not in flt or "B" not in d:
                    continue
                H = len(d["B"])
                rms = d.get("rms", 1.0)
                pn = np.float32(d.get("proj_norm", 0.0))
                pt = np.float32(d["proj_targ"]) if "proj_targ" in d else np.float32(rms * math.sqrt(H) * 0.25)
                span = np.float32(pt - pn)
                if abs(span) < 1e-4:
                    span = np.float32(-1e-4 if span < 0 else 1e-4)
                sb = None
                if action == "steer" and mm["steer_scale"]:
                    amp = np.float32(mm["steer_scale"]) * (np.float32(rms) * np.float32(math.sqrt(np.float32(H))))
                    sb = (d["B"].astype(np.float32) * amp).astype(np.float32)
                per_site.setdefault(self.site_index[key], []).append((mi, d["B"], pn, span, np.float32(mm["threshold"]), sb))
                nobs += 1
            if nobs == 0:
                raise ValueError(f"monitor {m['name']}: no site to observe")
            mm["sites_observed"] = nobs
            p.monitors.append(mm)
        p.n_mon = len(p.monitors)
        p.per_site, p.shas = per_site, shas      # kept for the graph controller (graph.py)
        p.mon_index = {m["name"]: i for i, m in enumerate(p.monitors)}
        p.any_steer_mon = any(m["action"] == "steer" and m["steer_scale"] for m in p.monitors)
        p.site_ops, p.watch_sites = {}, {}
        for si, lst in per_site.items():
            D = torch.from_numpy(np.stack([x[1] for x in lst]).astype(np.float32)).to(dev).to(dt)
            pn = torch.tensor([x[2] for x in lst], device=dev, dtype=torch.float32)
            span = torch.tensor([x[3] for x in lst], device=dev, dtype=torch.float32)
            thr = torch.tensor([x[4] for x in lst], device=dev, dtype=torch.float32)
            k = [j for j, x in enumerate(lst) if x[5] is not None]
            if k:
                sb = torch.from_numpy(np.stack([lst[j][5] for j in k])).to(dev).to(dt)
                sidx = torch.tensor(k, device=dev, dtype=torch.long)
            else:
                sb = sidx = None
            p.site_ops[si] = (D, pn, span, thr, sb, sidx)
            p.watch_sites[si] = torch.tensor([x[0] for x in lst], device=dev, dtype=torch.long)
        p.watch_list = {si: [x[0] for x in lst] for si, lst in per_site.items()}
        p.mon_first_site = [min((si for si, l in per_site.items() if any(x[0] == mi for x in l)), default=None)
                            for mi in range(p.n_mon)]
        # vectors: named steering terms
        p.vec_names, vec_sites, vdef, vmeta = [], [], [], []
        for v in spec.get("vectors") or []:
            alias = v.get("adapter") or v["name"]
            if alias not in carts:
                raise ValueError(f"vector {v['name']}: direction file '{alias}' is not in adapters")
            ss = {}
            for key in _expand_sites(v.get("sites"), self.sites):
                d = carts[alias].get(key)
                if d is None or "B" not in d:
                    continue
                H = len(d["B"])
                unit = np.float32(d.get("rms", 1.0)) * np.float32(math.sqrt(np.float32(H)))
                ss[self.site_index[key]] = (d["B"].astype(np.float32) * unit).astype(np.float32)
            if not ss:
                raise ValueError(f"vector {v['name']}: no site to steer")
            p.vec_names.append(v["name"])
            vec_sites.append(ss)
            vdef.append(float(v.get("scale", 0.0)))
            vmeta.append({"name": v["name"], "adapter": alias, "sites": len(ss), "scale": float(v.get("scale", 0.0))})
        p.n_vec = len(p.vec_names)
        p.vec_rows = vec_sites                   # per vector: {site index: direction * unit (float32)}
        p.vec_index = {n: i for i, n in enumerate(p.vec_names)}
        p.vec_default = np.asarray(vdef, dtype=np.float32)
        p.vec_meta = vmeta
        p.vec_first_site = [min(s) for s in vec_sites]
        p.site_vecs = {}
        for si in sorted({s for ss in vec_sites for s in ss}):
            idx = [vi for vi, ss in enumerate(vec_sites) if si in ss]
            V = torch.from_numpy(np.stack([vec_sites[vi][si] for vi in idx])).to(dev)   # multiplied in f32, then cast
            p.site_vecs[si] = (torch.tensor(idx, device=dev, dtype=torch.long), V)
        # loops
        n = self.loop.n
        p.loops, p.loops_dropped = normalize_loops(spec.get("layer_loops"), n)
        p.dyn, _ = normalize_loops(spec.get("dynamic_loops"), n, max_key="max_repeats")
        for b in p.dyn:
            if not b.get("name") or b["repeats"] < 2:
                raise LoopError("dynamic_loops entries need a 'name' and 'max_repeats' >= 2")
        if len({b["name"] for b in p.dyn}) != len(p.dyn):
            raise LoopError("dynamic_loops names must be unique")
        cur = 0
        for b in sorted(p.loops + p.dyn, key=lambda b: (b["start"], b["end"])):
            if b["start"] < cur:
                raise LoopError("layer_loops and dynamic_loops must not overlap")
            cur = b["end"]
        p.dyn_index = {b["name"]: i for i, b in enumerate(p.dyn)}
        p.adaptive = []
        for a in spec.get("adaptive_loops") or []:
            unknown = set(a) - {"monitor", "min_score", "max_score", "layer_loops"}
            if unknown:
                raise LoopError(f"adaptive_loops: keys {sorted(unknown)} are not supported (only loop promotion is "
                                f"ported; mlxcel's temperature / adapter / patch actions are not)")
            if a.get("monitor") not in p.mon_index:
                raise LoopError(f"adaptive_loops: monitor '{a.get('monitor')}' is not declared")
            blocks, _ = normalize_loops(a.get("layer_loops"), n)
            blocks = [b for b in blocks if b["repeats"] > 1]
            p.adaptive.append({"monitor": a["monitor"], "mon": p.mon_index[a["monitor"]],
                               "min_score": a.get("min_score"), "max_score": a.get("max_score"), "blocks": blocks})
        if p.adaptive and p.dyn:
            raise LoopError("a profile cannot combine adaptive_loops (decided once from the prompt) with "
                            "dynamic_loops (decided per token)")
        if (p.loops or p.dyn or p.adaptive) and n == 0:
            raise LoopError("layer looping is not available on this model (no decoder layers found)")
        # rules
        p.rules = []
        for r in spec.get("rules") or []:
            if r["monitor"] not in p.mon_index:
                raise ValueError(f"rule {r.get('name')}: monitor '{r['monitor']}' is not declared")
            do = r.get("do", "add")
            if do not in ("add", "remove", "block", "flag", "loop"):
                raise ValueError("rule 'do' must be add|remove|block|flag|loop")
            op = r.get("op", ">=")
            if op not in _OPS:
                raise ValueError("rule 'op' must be one of >=, <=, >, <")
            rr = {"name": r.get("name") or f"rule{len(p.rules)}", "monitor": r["monitor"], "mon": p.mon_index[r["monitor"]],
                  "op": op, "value": float(r.get("value", 0.6)), "phase": r.get("phase", "any"), "do": do,
                  "hold": int(r.get("hold", 0)), "timing": r.get("timing", "next"), "vec": None, "signed": 0.0,
                  "loop": None, "repeats": 0}
            if rr["phase"] not in ("any", "prefill", "decode") or rr["timing"] not in ("next", "same"):
                raise ValueError("rule 'phase' must be any|prefill|decode and 'timing' next|same")
            if do in ("add", "remove"):
                vn = r.get("vector")
                if vn not in p.vec_index:
                    raise ValueError(f"rule {rr['name']}: vector '{vn}' is not declared")
                rr["vec"] = p.vec_index[vn]
                rr["vector"] = vn
                sc = abs(float(r.get("scale", 0.22)))
                rr["signed"] = sc if do == "add" else -sc
                if rr["timing"] == "same":
                    f = p.mon_first_site[rr["mon"]]
                    if f is None or f >= p.vec_first_site[rr["vec"]]:
                        raise ValueError(f"rule {rr['name']}: timing=same needs monitor sites in earlier layers than "
                                         f"the steering sites")
            elif do == "loop":
                ln = r.get("loop")
                if ln not in p.dyn_index:
                    raise ValueError(f"rule {rr['name']}: loop '{ln}' is not in dynamic_loops")
                blk = p.dyn[p.dyn_index[ln]]
                rr["loop"] = ln
                rr["repeats"] = int(r.get("repeats", blk["repeats"]))
                if not 2 <= rr["repeats"] <= blk["repeats"]:
                    raise ValueError(f"rule {rr['name']}: repeats must be between 2 and max_repeats of '{ln}'")
                if rr["timing"] == "same":
                    f = p.mon_first_site[rr["mon"]]
                    last_site_in_block = self.site_index.get((blk["end"] - 1, "mlp"), -1)
                    if f is None or f > last_site_in_block:
                        raise ValueError(f"rule {rr['name']}: timing=same needs a monitor site at or before the last "
                                         f"layer of loop '{ln}'")
            elif rr["timing"] == "same":
                raise ValueError("timing=same is only for add/remove/loop rules")
            p.rules.append(rr)
        p.rule_index = {r["name"]: i for i, r in enumerate(p.rules)}
        p.same_rules = [i for i, r in enumerate(p.rules) if r["timing"] == "same" and r["do"] in ("add", "remove")]
        p.loop_rules = {}          # dynamic loop name -> [rule index]
        for i, r in enumerate(p.rules):
            if r["do"] == "loop":
                p.loop_rules.setdefault(r["loop"], []).append(i)
        p.required = frozenset(set(p.site_ops) | set(p.site_vecs))
        p.unique_ns = bool(p.loops or p.dyn or p.adaptive)
        if not p.required and not p.unique_ns and not allow_empty:
            raise ValueError("the profile has no monitor, vector or loop")
        canon = {k: spec.get(k) for k in ("monitors", "vectors", "rules", "block_mode", "layer_loops",
                                          "dynamic_loops", "adaptive_loops")}
        canon["adapters"] = shas
        p.digest = hashlib.sha256(json.dumps(canon, sort_keys=True, default=str).encode()).hexdigest()[:16]
        p.gen = 0
        # allocate the per-visit KV caches now, so a profile that does not fit fails at registration
        try:
            for b in p.loops:
                p.plan_refs.append(self.loop.acquire(b))
            for b in p.dyn:
                p.plan_refs.append(self.loop.acquire(b))
            for a in p.adaptive:
                for b in a["blocks"]:
                    p.plan_refs.append(self.loop.acquire(b))
        except Exception:
            self._drop_profile(p)
            raise
        return p

    def _drop_profile(self, p):
        for plan in p.plan_refs:
            self.loop.release(plan)
        p.plan_refs = []
        self.loop.gc()

    def _describe(self, p, **extra):
        n = self.loop.n
        d = {"name": p.name, "digest": p.digest, "gen": p.gen, "sites_required": len(p.required),
             "unique_namespace": p.unique_ns,
             "monitors": [{k: m[k] for k in ("name", "action", "threshold", "steer_scale", "decode", "sites_observed")}
                          for m in p.monitors],
             "vectors": p.vec_meta,
             "rules": [{k: r[k] for k in ("name", "monitor", "op", "value", "phase", "do", "hold", "timing", "signed",
                                          "loop", "repeats")} for r in p.rules], "block_mode": p.block_mode,
             "layer_loops": p.loops, "layer_loops_dropped": p.loops_dropped, "dynamic_loops": p.dyn,
             "adaptive_loops": [{k: a[k] for k in ("monitor", "min_score", "max_score", "blocks")} for a in p.adaptive],
             "physical_layers": n,
             "virtual_layers": len(expand_schedule(p.loops, n)) if p.loops else n}
        d.update(extra)
        return d

    def unregister(self, name):
        with self.lock:
            p = self.profiles.pop(name, None)
            if p is not None:
                self.gen += 1
                self._drop_profile(p)
        return {"name": name, "removed": p is not None, "gen": self.gen}

    # ------------------------------------------------------------------- requests ----

    def add_request(self, key, args, eos=1):
        """args: values that came with the request (vLLM `vllm_xargs` / SGLang `custom_params`).
        An unknown profile or a bad loop spec marks the request as failed (reported as HTTP 400)."""
        name, lc_id = args.get(K_PROFILE), args.get(K_ID)
        extras = any(args.get(k) is not None for k in (K_LOOPS, K_FORCE, K_CAPTURE, K_REF_STORE, K_REF_KL, K_SCORE))
        if not name and not lc_id and not extras:
            return None
        prof = self.profiles.get(name) if name else self.null_profile
        rs = ReqState(key, prof, str(lc_id) if lc_id is not None else None, bool(args.get(K_CONTROL)), eos)
        self.req[key] = rs
        self.acks.append(key)
        self.counters["requests"] += 1
        if name and prof is None:
            self._fail(rs, "validation_error", f"livectl: unknown profile '{name}' (not registered)")
        else:
            try:
                self._attach_extras(rs, args)
            except (LoopError, ValueError, TypeError, KeyError) as e:
                self._release_plans(rs)
                self._fail(rs, "validation_error", f"livectl: {e}")
        if rs.lc_id:
            self.by_id.setdefault(rs.lc_id, []).append(key)
            self.done.pop(rs.lc_id, None)
            pend = self.pending_ctl.pop(rs.lc_id, None)
            if pend and time.time() - pend[0] < PENDING_TTL and prof is not None and rs.armed and rs.failed is None:
                for s in pend[1]:
                    self._apply_control(rs, s)
        return rs

    def _attach_extras(self, rs, args):
        p = rs.prof
        n = self.loop.n
        inline = args.get(K_LOOPS)
        blocks = None
        if inline is not None:
            blocks, _ = normalize_loops(_as_json(inline), n)       # like mlxcel's override: replaces the profile's
        elif p.loops:
            blocks = p.loops
        for b in blocks or ():
            plan = self.loop.acquire(b)
            rs.plans_held.append(plan)
            rs.loops.append(ReqLoop(plan, b["repeats"], name=b.get("name")))
        if inline is not None and p.dyn:
            cur = 0
            for b in sorted(list(blocks) + p.dyn, key=lambda b: (b["start"], b["end"])):
                if b["start"] < cur:
                    raise LoopError("lc_loops overlaps a dynamic_loops block of the profile")
                cur = b["end"]
        for b in p.dyn:
            plan = self.loop.acquire(b)
            rs.plans_held.append(plan)
            rs.loops.append(ReqLoop(plan, b["repeats"], dynamic=True, name=b["name"]))
        if p.adaptive and not blocks:                              # mlxcel: only when no static loop is mounted
            for a in p.adaptive:
                lst = []
                for b in a["blocks"]:
                    plan = self.loop.acquire(b)
                    rs.plans_held.append(plan)
                    lst.append(ReqLoop(plan, b["repeats"], name=b.get("name")))
                rs.adaptive_rules.append(lst)
            rs.adaptive_pending = True
        f = args.get(K_FORCE)
        if f is not None:
            f = _as_json(f)
            rs.force = [int(x) for x in (f if isinstance(f, (list, tuple)) else [f])]
        rs.ref_store, rs.ref_kl = args.get(K_REF_STORE), args.get(K_REF_KL)
        rs.score = bool(args.get(K_SCORE) or rs.force or rs.ref_store or rs.ref_kl)
        cap = args.get(K_CAPTURE)
        if cap:
            spec = _as_json(cap) if isinstance(cap, str) and cap.startswith("[") else cap
            rs.capture = [self.site_index[k] for k in _expand_sites(spec, self.sites)]
            if not rs.capture:
                raise ValueError("lc_capture selects no site")
            if args.get(K_CAPTURE_STEPS):
                rs.capture_steps = []

    def _release_plans(self, rs):
        for plan in rs.plans_held:
            self.loop.release(plan)
        rs.plans_held = []
        rs.loops = []

    def finish_request(self, key):
        rs = self.req.pop(key, None)
        if rs is None:
            return
        rs.finished = True
        inline = any(pl.refs == 1 for pl in rs.plans_held)
        self._release_plans_keep_desc(rs)
        if inline and self.loop.cache_bytes > self.loop.budget // 2:
            self.loop.gc()
        if rs.lc_id:
            ks = self.by_id.get(rs.lc_id)
            if ks and key in ks:
                ks.remove(key)
                if not ks:
                    self.by_id.pop(rs.lc_id, None)
            self.done[rs.lc_id] = rs
            while len(self.done) > DONE_KEEP:
                self.done.popitem(last=False)

    def _release_plans_keep_desc(self, rs):
        for plan in rs.plans_held:
            self.loop.release(plan)
        rs.plans_held = []

    def observed(self, rs):
        """Number of forward passes of this request that the controller has seen."""
        return rs.steps

    def _fail(self, rs, code, msg):
        if rs.failed is None:
            rs.failed = {"code": code, "message": msg, "step": rs.steps}
            self.failed[rs.key] = (code, msg)
            self.counters["failed"] += 1

    def take_failed(self):
        f, self.failed = self.failed, {}
        return f

    def take_stops(self):
        f, self.stops = self.stops, {}
        return f

    def _force(self, rs, row, forced):
        """Replace the token of this step by EOS and tell the adapter to end the request (so it also stops under
        settings such as ignore_eos)."""
        forced.append((row, rs.eos))
        if not rs.forcing:
            rs.forcing = True
            self.stops[rs.key] = rs.block_by or "blocked"

    # ------------------------------------------------------------- pass handling ----

    def begin_pass(self, rows, T, T_pad, R):
        """rows: [(request key, index in batch, first token row, end, phase[, tokens already computed])]
        phase is 'prefill' (last or only prompt chunk), 'prefill_partial' or 'decode'."""
        c = self.counters
        c["passes"] += 1
        self._logit_ops = None
        groups = {}
        extra = {}
        for row in rows:
            key, b, s, e, ph = row[:5]
            rs = self.req.get(key)
            if rs is None or rs.prof is None or rs.failed is not None:
                continue
            g = groups.get(id(rs.prof))
            if g is None:
                g = groups[id(rs.prof)] = _Group()
                g.prof, g.states, g.rows, g.phase, g.last_tok = rs.prof, [], [], [], []
                g.slot_of_tok = []
            g.states.append(rs)
            g.rows.append(b)
            g.phase.append(ph)
            g.last_tok.append(e - 1)
            g.slot_of_tok.append((s, e))
            extra[b] = row[5] if len(row) > 5 else 0
        if not groups:
            self.batch = None
            self.loop.begin(None)
            return
        c["active_passes"] += 1
        bt = _Batch()
        bt.T, bt.T_pad, bt.R = int(T), int(T_pad), int(R)
        bt.hit = set()
        bt.groups = list(groups.values())
        bt.lp, bt.rowinfo, bt.cap = None, {}, None
        dev = self.device
        lp = None
        for g in bt.groups:
            p = g.prof
            n = g.n = len(g.rows)
            spans = g.slot_of_tok
            g.last_tok = torch.tensor(g.last_tok, device=dev, dtype=torch.long)
            g.last_req = torch.tensor(g.rows, device=dev, dtype=torch.long)
            g.M = []
            g.acc = torch.zeros((n, p.n_mon), device=dev, dtype=torch.float32) if p.n_mon else None
            g.cnt = [0] * p.n_mon
            g.cnt_t = None
            g.steer_gain = None
            g.C = g.Cn = g.active = g.gain_t = None
            g.any_coef = False
            g.same, g.same_mask, g.same_loop = [], {}, {}
            if p.any_steer_mon and any(rs.steer_gain != 1.0 for rs in g.states):
                g.steer_gain = torch.tensor([rs.steer_gain for rs in g.states], device=dev, dtype=torch.float32)
            same = self._rule_state(g)
            if p.n_vec:
                g.C = torch.from_numpy(g.Cn).to(dev).clone()   # .clone(): on CPU from_numpy shares g.Cn
                for ri, elig in same:
                    r = p.rules[ri]
                    sc = torch.tensor([rs.rule_scale.get(ri, r["signed"]) * rs.gain if ok else 0.0
                                       for rs, ok in zip(g.states, elig)], device=dev, dtype=torch.float32)
                    g.same.append([ri, p.vec_first_site[r["vec"]], sc, False])
            if p.any_steer_mon or p.n_vec:
                sot = torch.full((bt.T_pad,), n, device=dev, dtype=torch.long)
                for i, (a, e) in enumerate(spans):
                    sot[a:e] = i
                g.slot_of_tok = sot
                sor = torch.full((max(bt.R, 1),), n, device=dev, dtype=torch.long)
                sor[g.last_req] = torch.arange(n, device=dev)
                g.slot_of_req = sor
            else:
                g.slot_of_tok = g.slot_of_req = None
            # loops and captures are per request
            for i, rs in enumerate(g.states):
                b = g.rows[i]
                if rs.loops or rs.adaptive_pending:
                    if rs.steps == 0 and extra.get(b, 0) > 0:
                        self._fail(rs, "livectl_loop_prefix_cache",
                                   "livectl: a looping request started from cached prefix tokens; its per-visit KV "
                                   "caches do not cover them (loop requests must use a private cache namespace)")
                        continue
                    if lp is None:
                        lp = LoopPass(bt.T_pad, bt.R, dev)
                    bt.rowinfo[b] = (g, i, rs)
                    commit = {}
                    for rl in rs.loops:
                        if not rl.dynamic:
                            continue
                        r_now = 1
                        if rl.forced is not None:
                            r_now = rl.forced
                        else:
                            for ri in p.loop_rules.get(rl.name, ()):
                                if g.active[i, ri]:
                                    r_now = max(r_now, p.rules[ri]["repeats"])
                        commit[id(rl)] = r_now
                    self.loop.add_row(lp, b, spans[i], rs.loops, commit)
                    for rl in rs.loops:
                        if rl.dynamic and rl.forced is None and g.phase[i] != "prefill_partial" and any(
                                p.rules[ri]["timing"] == "same" and rs.rule_mode.get(ri, "auto") == "auto"
                                and not g.active[i, ri] for ri in p.loop_rules.get(rl.name, ())):
                            lp.pps[rl.plan.key].same.append((b, rl))
                    if rs.adaptive_pending:
                        if g.phase[i] == "prefill" and extra.get(b, 0) == 0:
                            lp.spans[b] = spans[i]
                            lp.adaptive.append(b)
                        else:
                            self._fail(rs, "livectl_adaptive_chunked",
                                       "livectl: adaptive_loops need the whole prompt in a single prefill step "
                                       "(the prompt was chunked or partly served from the prefix cache)")
                if rs.capture is not None and g.phase[i] != "prefill_partial" and (
                        (rs.captured is None and g.phase[i] == "prefill")
                        or (rs.capture_steps is not None and len(rs.capture_steps) < CAPTURE_STEPS_MAX)):
                    rs.capbuf = {}
                    if bt.cap is None:
                        bt.cap = {}
                    for si in rs.capture:
                        bt.cap.setdefault(si, []).append((rs, spans[i][1] - 1, b))
        if lp is not None:
            for g in bt.groups:
                if g.prof.n_mon:
                    g.cnt_t = torch.zeros((g.n, g.prof.n_mon), device=dev, dtype=torch.float32)
        bt.lp = lp
        self.loop.begin(lp)
        self.batch = bt

    def _rule_state(self, g):
        """Host-side state of one profile group for the coming pass: which rules are on (forced by control, or
        still held from an earlier step), the resulting vector coefficients per request, and for every
        timing=same add/remove rule which requests may still decide in this pass.  Sets g.active, g.Cn,
        g.any_coef and returns [(rule index, [eligible per request])]."""
        p, n = g.prof, len(g.states)
        nr = len(p.rules)
        if nr:
            act = np.zeros((n, nr), dtype=bool)
            for i, rs in enumerate(g.states):
                for ri in range(nr):
                    mode = rs.rule_mode.get(ri, "auto")
                    if mode == "on":
                        act[i, ri] = True
                    elif mode == "auto" and rs.hold[ri] != 0:
                        act[i, ri] = True
                        if rs.hold[ri] > 0:
                            rs.hold[ri] -= 1
            g.active = act
        same = []
        if p.n_vec:
            Cn = np.zeros((n, p.n_vec), dtype=np.float32)
            for i, rs in enumerate(g.states):
                cf = rs.coef.copy()
                for ri, r in enumerate(p.rules):
                    if r["vec"] is not None and g.active[i, ri]:
                        cf[r["vec"]] += rs.rule_scale.get(ri, r["signed"])
                Cn[i] = cf * np.float32(rs.gain)
            g.Cn = Cn
            g.any_coef = bool(np.any(Cn != 0))
            for ri in p.same_rules:
                r = p.rules[ri]
                elig = [(rs.rule_mode.get(ri, "auto") == "auto") and not g.active[i, ri]
                        and g.phase[i] != "prefill_partial"
                        and (r["phase"] == "any" or g.phase[i] == r["phase"]) for i, rs in enumerate(g.states)]
                if any(elig):
                    same.append((ri, elig))
        return same

    def abort_pass(self):
        """The forward pass raised, or there is nothing to track: drop the pass state and restore KV bindings."""
        self.batch = None
        self._logit_ops = None
        if self.loop.lp is not None:
            self.loop.end()

    def _mean_z(self, g):
        """Mean z per (request, monitor) over everything observed so far in this pass."""
        p = g.prof
        if g.cnt_t is not None:
            return g.acc / g.cnt_t.clamp(min=1.0)
        return g.acc / torch.tensor([max(c, 1) for c in g.cnt], device=g.acc.device, dtype=torch.float32)

    def on_site(self, si, out):
        c = self.counters
        c["hook_calls"] += 1
        if self._st is not None:
            return self._st_site(si, out)
        bt = self.batch
        if bt is None:
            return None
        is_tuple = isinstance(out, (tuple, list))
        o = out[0] if is_tuple else out
        if o.dim() != 2:
            c["unmapped"] += 1
            return None
        T = o.shape[0]
        if T == bt.T_pad or T == bt.T:
            per_tok = True
        elif T == bt.R:
            per_tok = False                 # a path that computes one row per request
        else:
            c["unmapped"] += 1
            return None
        c["active_hook_calls"] += 1
        bt.hit.add(si)
        lp = bt.lp
        live = lp.live if lp is not None else None
        if bt.cap is not None and (lp is None or not lp.replaying) and si in bt.cap:
            for rs, tok, b in bt.cap.pop(si):
                rs.capbuf[si] = o[tok if per_tok else b].float()
        new = None
        for g in bt.groups:
            p = g.prof
            op = p.site_ops.get(si)
            vs = p.site_vecs.get(si)
            if op is None and vs is None:
                continue
            add = None
            if op is not None:
                D, pn, span, thr, sb, sidx = op
                L = o[g.last_tok if per_tok else g.last_req]            # the clean branch output, before steering [n, H]
                z = ((L @ D.t()).float() - pn) / span                  # dot product in the activation dtype, then f32
                w = p.watch_sites[si]
                if g.cnt_t is None:
                    g.acc.index_add_(1, w, z)
                    for mi in p.watch_list[si]:
                        g.cnt[mi] += 1
                else:
                    # with loops in the batch a site can be visited several times; a visit counts only for the
                    # rows it is real for (mlxcel averages over every visit)
                    lw = live[g.last_req][:, None] if live is not None else None
                    g.acc.index_add_(1, w, z if lw is None else z * lw)
                    g.cnt_t.index_add_(1, w, torch.ones_like(z) if lw is None else lw.expand_as(z))
                if sb is not None:
                    mask = (z[:, sidx] >= thr[sidx])
                    mf = mask.float()
                    g.M.append(mf.sum(1) if live is None else mf.sum(1) * live[g.last_req])
                    if g.steer_gain is not None:
                        mf = mf * g.steer_gain[:, None]
                    add = mf.to(o.dtype) @ sb
            if vs is not None:
                vidx, V = vs
                if g.same:
                    for ent in g.same:
                        if not ent[3] and si >= ent[1]:
                            self._decide_same(g, ent, si)
                if g.any_coef:
                    a2 = (g.C[:, vidx] @ V).to(o.dtype)
                    add = a2 if add is None else add + a2
            if add is not None:
                add = torch.cat([add, torch.zeros_like(add[:1])], 0)
                sel = g.slot_of_tok[:T] if per_tok else g.slot_of_req[:T]
                new = (o if new is None else new) + add[sel]
                c["inject_adds"] += 1
        if new is None:
            return None
        return (new,) + tuple(out[1:]) if is_tuple else new

    def _decide_same(self, g, ent, si):
        """Same-step decision: use the mean z of the monitor sites seen before this steering site and raise the
        coefficient from this token on."""
        p = g.prof
        ri = ent[0]
        r = p.rules[ri]
        ent[3] = True
        if g.cnt_t is not None:
            cnt = g.cnt_t[:, r["mon"]]
            pm = g.acc[:, r["mon"]] / cnt.clamp(min=1.0)
            seen = cnt > 0
        else:
            if g.cnt[r["mon"]] == 0:
                return
            pm = g.acc[:, r["mon"]] / float(g.cnt[r["mon"]])
            seen = True
        mask = _OPS[r["op"]](pm, r["value"]) & (ent[2] != 0) & seen
        g.C[:, r["vec"]] += mask.float() * ent[2]
        g.any_coef = True
        g.same_mask[ri] = mask

    # ---- callbacks from the loop engine ----

    def _loop_decide_same(self, lp, pp):
        """At the end of the engine's first pass through a block: per-token rules with timing=same decide, from
        the monitor sites seen so far, how many passes this token commits."""
        bt = self.batch
        cache = {}
        for b, rl in pp.same:
            g, i, rs = bt.rowinfo[b]
            p = g.prof
            if id(g) not in cache:
                cache[id(g)] = (self._mean_z(g).cpu().numpy(),
                                g.cnt_t.cpu().numpy() if g.cnt_t is not None else None)
            z, cnt = cache[id(g)]
            best = pp.commit[b]
            for ri in p.loop_rules.get(rl.name, ()):
                r = p.rules[ri]
                if r["timing"] != "same" or rs.rule_mode.get(ri, "auto") != "auto" or g.active[i, ri]:
                    continue
                decide = "prefill" if g.phase[i] == "prefill" else "decode"
                if r["phase"] not in ("any", decide) or (cnt is not None and cnt[i, r["mon"]] <= 0):
                    continue
                if _OPS[r["op"]](float(z[i, r["mon"]]), r["value"]):
                    best = max(best, r["repeats"])
                    g.same_loop[(i, ri)] = True
            pp.commit[b] = min(best, pp.run[b])

    def _loop_decide_adaptive(self, lp):
        """mlxcel `evaluate_adaptive_loops`: among the rules whose monitor score is in range and that carry loops,
        the one with the highest lower bound wins.  Returns {batch index: [ReqLoop]} for the rows that fired."""
        bt = self.batch
        fired, zc = {}, {}
        for b in lp.adaptive:
            g, i, rs = bt.rowinfo[b]
            p = g.prof
            if id(g) not in zc:
                zc[id(g)] = self._mean_z(g).cpu().numpy()
            z = zc[id(g)]
            best = None
            probe = None
            for k, a in enumerate(p.adaptive):
                score = float(z[i, a["mon"]])
                if probe is None or score > probe[1]:
                    probe = (k, score)
                lo, hi = a["min_score"], a["max_score"]
                eff = lo if lo is not None else (0.50 if hi is None else float("-inf"))
                ok = score >= eff and (hi is None or score <= hi)
                if ok and a["blocks"] and (best is None or eff > best[2]):
                    best = (k, score, eff)
            rs.adaptive_pending = False
            n = self.loop.n
            if best is not None:
                a = p.adaptive[best[0]]
                rs.loops = list(rs.adaptive_rules[best[0]])
                fired[b] = rs.loops
                rs.adaptive = {"triggered": True, "monitor": a["monitor"], "score": best[1],
                               "min_score": a["min_score"], "max_score": a["max_score"], "physical_layers": n,
                               "virtual_layers": len(expand_schedule(a["blocks"], n)), "layer_loops": a["blocks"]}
                if g.acc is not None:                 # the re-run observes again; drop the first pass for this row
                    g.acc[i] = 0.0
                    g.cnt_t[i] = 0.0
            else:
                a = p.adaptive[probe[0]]
                rs.adaptive = {"triggered": False, "monitor": a["monitor"], "score": probe[1],
                               "min_score": a["min_score"], "max_score": a["max_score"], "physical_layers": n,
                               "virtual_layers": n}
        return fired

    def _missing(self, bt, g):
        """None when every site this profile needs was really computed in this pass, else the error text."""
        p = g.prof
        missing = len(p.required - bt.hit)
        if missing:
            return (f"livectl: probe hooks did not fire -- {len(p.required) - missing} of {len(p.required)} sites "
                    f"were called in this step (is the engine running a compiled / CUDA-graph forward?)")
        return None

    def _collect(self, bt, g):
        """Bring the numbers of this group to the host in one transfer:
        [n, monitors (mean z) + (1 if conditional steering: number of sites injected) + same-rules that decided]."""
        p = g.prof
        parts = []
        if p.n_mon:
            parts.append(self._mean_z(g))
        ninj = 0
        if g.M:
            parts.append(torch.stack(g.M, 0).sum(0)[:, None])
            ninj = 1
        sm_keys = sorted(g.same_mask)
        for ri in sm_keys:
            parts.append(g.same_mask[ri].float()[:, None])
        host = torch.cat(parts, 1).cpu().numpy() if parts else None
        return host, ninj, sm_keys

    def end_pass(self):
        """After the forward pass, before sampling.  Returns the rows whose token must be forced: [(row, eos)].
        Adapters call `apply_logits(logits)` next; it applies these and the scoring operations."""
        bt = self.batch
        self.batch = None
        forced = []
        if bt is None:
            self.loop.begin(None)
            return forced
        lp = bt.lp
        loop_err = self.loop.end()
        ops = []
        for g in bt.groups:
            p = g.prof
            n = g.n
            miss = self._missing(bt, g)
            if miss:
                for i, rs in enumerate(g.states):
                    self._fail(rs, "livectl_hook_not_fired", miss)
                    forced.append((g.rows[i], rs.eos))
                continue
            host, ninj, sm_keys = self._collect(bt, g)
            for i, rs in enumerate(g.states):
                if rs.failed is not None:
                    forced.append((g.rows[i], rs.eos))
                    continue
                b = g.rows[i]
                if lp is not None and b in bt.rowinfo and loop_err:
                    self._fail(rs, "livectl_hook_not_fired", loop_err)
                    forced.append((b, rs.eos))
                    continue
                ph = g.phase[i]
                z = host[i, :p.n_mon] if p.n_mon else ()
                inj = int(host[i, p.n_mon]) if ninj else 0
                same = {ri: bool(host[i, p.n_mon + ninj + j]) for j, ri in enumerate(sm_keys)}
                for (gi, ri) in g.same_loop:
                    if gi == i:
                        same[ri] = True
                if rs.force_next or rs.forcing:       # a stopped request emits EOS until it ends
                    rs.force_next = False
                    self._force(rs, b, forced)
                active = []
                if ph != "prefill_partial":
                    decide = "prefill" if ph == "prefill" else "decode"
                    for mi, mon in enumerate(p.monitors):
                        if mon["action"] == "block" and not rs.blocked and (decide == "prefill" or mon["decode"]) \
                                and z[mi] >= mon["threshold"]:
                            self._block(rs, b, decide, "monitor:" + mon["name"], forced)
                    for ri, r in enumerate(p.rules):
                        mode = rs.rule_mode.get(ri, "auto")
                        on = bool(g.active[i, ri]) or same.get(ri, False)
                        cond = (r["phase"] == "any" or r["phase"] == decide) and bool(_OPS[r["op"]](z[r["mon"]], r["value"]))
                        if mode == "auto":
                            if r["timing"] == "same":
                                if same.get(ri):
                                    rs.hold[ri] = -1 if r["hold"] < 0 else max(rs.hold[ri], r["hold"])
                            elif cond and r["do"] in ("add", "remove", "loop"):
                                rs.hold[ri] = -1 if r["hold"] < 0 else (max(rs.hold[ri], r["hold"] + 1) if rs.hold[ri] >= 0 else -1)
                        if cond and mode != "off":
                            if r["do"] == "block" and not rs.blocked:
                                self._block(rs, b, decide, "rule:" + r["name"], forced)
                            elif r["do"] == "flag":
                                rs.events.append({"step": rs.steps, "rule": r["name"], "z": float(z[r["mon"]])})
                        if on:
                            active.append(ri)
                    if rs.stop and not rs.blocked:
                        self._block(rs, b, decide, "control", forced, force_now=True)
                    if rs.score:
                        ops.append((b, rs))
                if rs.capbuf is not None:
                    buf, rs.capbuf = rs.capbuf, None
                    if len(buf) != len(rs.capture):
                        self._fail(rs, "livectl_hook_not_fired",
                                   "livectl: probe hooks did not fire -- nothing was captured in this step")
                        forced.append((b, rs.eos))
                    else:
                        v = torch.stack([buf[si] for si in rs.capture], 0).cpu().numpy().astype("<f4")
                        pack = {"sites": [f"{self.sites[si][0]}.{self.sites[si][1]}" for si in rs.capture],
                                "shape": list(v.shape), "dtype": "float32",
                                "b64": base64.b64encode(v.tobytes()).decode()}
                        if rs.captured is None:
                            rs.captured = pack
                        if rs.capture_steps is not None:
                            rs.capture_steps.append(pack["b64"])
                if p.keep_trace:
                    cf = g.Cn[i].tolist() if g.Cn is not None else []
                    for ri in sm_keys:
                        if same.get(ri) and p.rules[ri]["vec"] is not None:
                            r = p.rules[ri]
                            cf[r["vec"]] += rs.rule_scale.get(ri, r["signed"]) * rs.gain
                    rec = [rs.steps, ph, [float(x) for x in z], inj, active, cf]
                    if lp is not None and b in bt.rowinfo and rs.loops:
                        rec.append({"loops": {(rl.name or f"{rl.plan.start}-{rl.plan.end}"):
                                              lp.pps[rl.plan.key].commit.get(b, 1) for rl in rs.loops
                                              if rl.plan.key in lp.pps}})
                    rs.trace.append(rec)
                rs.steps += 1
        self._logit_ops = (forced, ops) if (forced or ops) else None
        self.counters["forced_eos"] += len(forced)
        return forced

    @property
    def has_logit_ops(self):
        return self._logit_ops is not None

    def apply_logits(self, logits):
        """Called by the adapter with the next-token logits [requests in batch, vocab] right before sampling.
        Scores (log-prob of a forced token, entropy, KL against a stored reference) are read from the untouched
        distribution; then forced tokens (teacher forcing, or EOS for blocked / failed requests) are applied."""
        ops, self._logit_ops = self._logit_ops, None
        if ops is None:
            return
        forced, score = ops
        if score:
            vals, meta = [], []
            for row, rs in score:
                lp_ = torch.log_softmax(logits[row].float(), -1)
                k = rs.sampled
                rs.sampled += 1
                ent = -(lp_.exp() * lp_).sum()
                kl = tok_lp = None
                if k == 0 and rs.ref_store:
                    self.refs[str(rs.ref_store)] = lp_.clone()
                    self.refs.move_to_end(str(rs.ref_store))
                    while len(self.refs) > REF_KEEP:
                        self.refs.popitem(last=False)
                if k == 0 and rs.ref_kl:
                    ref = self.refs.get(str(rs.ref_kl))
                    if ref is None:
                        rs.events.append({"step": k, "error": f"reference '{rs.ref_kl}' is not stored"})
                    else:
                        kl = (ref.exp() * (ref - lp_)).sum().clamp(min=0.0)
                tok = None
                if rs.force is not None and k < len(rs.force):
                    tok = rs.force[k]
                    tok_lp = lp_[tok]
                    logits[row] = float("-inf")
                    logits[row, tok] = 0.0
                z = ent.new_zeros(())
                vals.append(torch.stack([ent, kl if kl is not None else z, tok_lp if tok_lp is not None else z]))
                meta.append((rs, kl is not None, tok))
            host = torch.stack(vals, 0).cpu().numpy()
            for (rs, has_kl, tok), v in zip(meta, host):
                d = {"entropy": float(v[0])}
                if has_kl:
                    d["kl"] = float(v[1])
                if tok is not None:
                    d["token"], d["logprob"] = int(tok), float(v[2])
                if rs.trace:
                    rec = rs.trace[-1]
                    if len(rec) > 6:
                        rec[6]["score"] = d
                    else:
                        rec.append({"score": d})
        if forced:
            idx = torch.tensor([r for r, _ in forced], device=logits.device, dtype=torch.long)
            eos = torch.tensor([e for _, e in forced], device=logits.device, dtype=torch.long)
            logits[idx] = float("-inf")
            logits[idx, eos] = 0.0

    def _block(self, rs, row, phase, by, forced, force_now=False):
        rs.blocked, rs.block_step, rs.block_by = True, rs.steps, by
        if rs.prof.block_mode == "drop" or phase == "prefill" or force_now:
            if not rs.forcing:
                self._force(rs, row, forced)      # EOS instead of the token of this step
        else:
            rs.force_next = True                  # mlxcel: emit the token of the step that fired, stop on the next

    # ------------------------------------------------------------- live control ----

    def _apply_control(self, rs, s):
        p = rs.prof
        if "gain" in s:
            rs.gain = float(s["gain"])
        if "steer_gain" in s:
            rs.steer_gain = float(s["steer_gain"])
        for vn, val in (s.get("vectors") or {}).items():
            if vn not in p.vec_index:
                raise ValueError(f"vector '{vn}' is not in profile {p.name}")
            rs.coef[p.vec_index[vn]] = float(val)
        for rn, rv in (s.get("rules") or {}).items():
            if rn not in p.rule_index:
                raise ValueError(f"rule '{rn}' is not in profile {p.name}")
            ri = p.rule_index[rn]
            if isinstance(rv, str):
                rv = {"mode": rv}
            if "mode" in rv:
                if rv["mode"] not in ("on", "off", "auto"):
                    raise ValueError("mode must be on|off|auto")
                rs.rule_mode[ri] = rv["mode"]
                if rv["mode"] != "auto":
                    rs.hold[ri] = 0
            if "scale" in rv:
                sc = abs(float(rv["scale"]))
                rs.rule_scale[ri] = sc if p.rules[ri]["do"] != "remove" else -sc
        for ln, val in (s.get("loops") or {}).items():
            rl = next((x for x in rs.loops if x.dynamic and x.name == ln), None)
            if rl is None:
                raise ValueError(f"dynamic loop '{ln}' is not on this request")
            if val in ("auto", None):
                rl.forced = None
            else:
                v = int(val)
                if not 1 <= v <= rl.repeats:
                    raise ValueError(f"loop '{ln}': passes must be between 1 and {rl.repeats}")
                rl.forced = v
        if s.get("stop"):
            rs.stop = True
        rs.ctl_n += 1
        rs.events.append({"step": rs.steps, "control": {k: v for k, v in s.items()}})
        self.counters["controls"] += 1

    def control(self, lc_id, s):
        keys = self.by_id.get(str(lc_id))
        if not keys:
            if str(lc_id) in self.done:
                return {"success": False, "message": "request already finished"}
            self.pending_ctl.setdefault(str(lc_id), [time.time(), []])[1].append(s)
            now = time.time()
            for k in [k for k, v in self.pending_ctl.items() if now - v[0] > PENDING_TTL]:
                self.pending_ctl.pop(k, None)
            return {"success": True, "pending": True, "message": "request not started yet: applied when it starts"}
        out = []
        for k in keys:
            rs = self.req[k]
            if rs.prof is None:
                return {"success": False, "message": "the request has no profile"}
            only_stop = set(s) <= {"stop"}
            if not rs.armed and not only_stop:
                return {"success": False,
                        "message": "control not armed for this request (send lc_control=1 with the request)"}
            self._apply_control(rs, s)
            out.append({"applied_at_step": rs.steps, "gain": rs.gain, "coef": rs.coef.tolist() if rs.coef is not None else []})
        return {"success": True, "requests": out}

    # ------------------------------------------------------------------ self-test ----

    def _st_site(self, si, out):
        st = self._st
        o = out[0] if isinstance(out, (tuple, list)) else out
        st["hits"].setdefault(si, []).append(float(o.float().abs().mean()))
        d = st.get("delta")
        if d is not None and si == d[0]:
            new = o * (1.0 + d[1])
            return (new,) + tuple(out[1:]) if isinstance(out, (tuple, list)) else new
        return None

    def selftest(self, run):
        """Check once that the hooks really act on the engine's forward pass.  `run()` must execute one forward
        pass of the engine the way real requests run.  Three passes: plain, a small steering at the first site,
        and a small layer loop.  Raises SelfTestError with the reason when something is not as expected."""
        if not self.installed:
            raise SelfTestError("livectl self-test: hooks were not installed")
        n_sites, n = len(self.sites), self.loop.n
        rep = {"sites": n_sites, "layers": n, "ok": False}
        self.selftest_report = rep

        def one(delta=None, lp=None):
            self._st = {"hits": {}, "delta": delta}
            self.loop.trace_layers = []
            self.loop.begin(lp)
            try:
                run()
            finally:
                st, self._st = self._st, None
                layers, self.loop.trace_layers = self.loop.trace_layers, None
                err = self.loop.end() if lp is not None else None
                self.loop.lp = None
            return st["hits"], layers, err

        def bad(msg):
            rep["error"] = msg
            msg += f" [report: {json.dumps(rep)}]"
            raise SelfTestError(
                "livectl self-test failed: " + msg + ". The hooks do not act on this engine's forward pass, so "
                "profiles would be ignored. Run the engine in eager mode (vLLM: --enforce-eager --optimization-level 0;"
                " SGLang: --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled), or see "
                "compat.md. Set LIVECTL_SELFTEST=warn to start anyway (profile requests then fail with an error).")

        h0, l0, _ = one()
        if len(h0) != n_sites or any(len(v) != 1 for v in h0.values()):
            bad(f"{len(h0)} of {n_sites} probe sites were called in a plain forward pass")
        if n and l0 != list(range(n)):
            bad(f"decoder-layer hooks fired {len(l0)} times, expected layers 0..{n - 1} in order")
        rep["site_abs_mean_first"] = [h0[s][0] for s in range(min(4, n_sites))]
        # steer the first site that carries a signal (in a dummy pass the attention branches can be all zero)
        tgt = next((s for s in range(n_sites) if abs(h0[s][0]) > 1e-8), None)
        if tgt is None or tgt >= n_sites - 1:
            bad("no probe site carries a non-zero activation in the self-test pass")
        rep["steer_site"] = f"{self.sites[tgt][0]}.{self.sites[tgt][1]}"
        h1, _, _ = one(delta=(tgt, 0.05))
        if len(h1) != n_sites:
            bad("probe sites were not called in the steered pass")
        rel = [abs(h1[s][0] - h0[s][0]) / (abs(h0[s][0]) + 1e-9) for s in range(n_sites)]
        rep["repeat_max_rel"] = max(rel[:tgt + 1])
        rep["steer_effect_max_rel"] = max(rel[tgt + 1:])
        if rep["repeat_max_rel"] > 1e-2:
            bad("the same forward pass gave different activations twice (the self-test pass is not repeatable)")
        if rep["steer_effect_max_rel"] < 1e-6:
            bad("a small steering at one site did not change any later site")
        if n >= 4:
            s0 = 1
            blocks, _ = normalize_loops([{"start": s0, "end": s0 + 2, "repeats": 2}], n)
            try:
                plan = self.loop.acquire(blocks[0])
            except LoopError as e:
                bad(f"per-visit KV cache allocation failed ({e})")
            try:
                lp = LoopPass(0, 0, self.device)
                lp.all_rows = True
                from .loops import _PlanPass
                pp = lp.pps[plan.key] = _PlanPass(plan)
                pp.rmax = 2
                lp.by_end.setdefault(plan.end, []).append(pp)
                lp.capture.update(range(plan.start, plan.end))
                h2, l2, err = one(lp=lp)
                rep["loop_replay_calls"] = lp.calls
            finally:
                self.loop.release(plan)
                self.loop.gc()
            if err:
                bad(err)
            if lp.calls != 2:
                bad(f"the test loop re-ran {lp.calls} layers, expected 2")
            twice = [s for s, v in h2.items() if len(v) == 2]
            if sorted(twice) != sorted(self.site_index[(l, b)] for l in (s0, s0 + 1) for b in ("attn", "mlp")
                                       if (l, b) in self.site_index):
                bad("the looped layers' sites were not visited twice")
            after = [abs(h2[s][0] - h0[s][0]) / (abs(h0[s][0]) + 1e-9) for s in range(n_sites)
                     if self.sites[s][0] >= s0 + 2]
            rep["loop_effect_max_rel"] = max(after) if after else 0.0
            if not after or max(after) < 1e-6:
                bad("the test loop did not change the layers after it")
        rep["ok"] = True
        return rep

    # ------------------------------------------------------------------ control calls ----

    def handle(self, payload):
        op = payload.get("op")
        try:
            with self.lock:
                if op == "register":
                    r = self.register(payload["spec"])
                elif op == "unregister":
                    r = self.unregister(payload["name"])
                elif op == "list":
                    r = {"gen": self.gen, "profiles": [self._describe(p) for p in self.profiles.values()]}
                elif op == "control":
                    r = self.control(payload["id"], payload.get("set") or {})
                elif op == "trace":
                    r = self.trace(payload["id"], int(payload.get("cursor", 0)))
                elif op == "take_events":
                    acks, self.acks = self.acks, []
                    r = {"failed": self.take_failed(), "stops": self.take_stops(), "acks": acks}
                elif op == "status":
                    r = {"info": self.info, "installed": self.installed, "gen": self.gen, "counters": dict(self.counters),
                         "profiles": {n: p.digest for n, p in self.profiles.items()},
                         "unique": {n: p.unique_ns for n, p in self.profiles.items()},
                         "live": [rs.summary() for rs in self.req.values() if rs.prof is not None],
                         "live_ids": sorted(self.by_id), "loops": self.loop.status(),
                         "selftest": self.selftest_report, "refs": list(self.refs)}
                else:
                    return {"ok": False, "error": f"unknown op {op!r}"}
            return {"ok": True, "result": r}
        except Exception as e:           # a failing control call must not kill the engine; report it to the caller
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def trace(self, lc_id, cursor=0):
        lc_id = str(lc_id)
        keys = self.by_id.get(lc_id)
        if keys:
            return self.req[keys[0]].summary(trace_from=cursor)
        rs = self.done.get(lc_id)
        if rs is not None:
            return rs.summary(trace_from=cursor)
        return {"id": lc_id, "found": False}
