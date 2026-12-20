#!/usr/bin/env python3
# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
lcclient -- test client.  Talks to a running vLLM / SGLang server over HTTP only.

  c = Client("vllm")           # 127.0.0.1:8100, per-request options travel in `vllm_xargs`
  c = Client("sgl")            # 127.0.0.1:8200, per-request options travel in `sampling_params.custom_params`
  rows = c.gen(id_lists, max_tokens, profiles=..., tags=..., extras=..., logprobs=20,
               mode="single" | "concurrent" | "batch")
One row: text, token_ids, finish_reason, logprobs[step]{token id: logprob}, cached_tokens, status, error and,
when a tag was given, the per-step record: trace, inject, coef, rules_on, extra, blocked, block_step, steps.

Environment: LIVECTL_TEST_MODEL (model path or id), LIVECTL_TEST_ADAPTERS (directory with direction files),
LIVECTL_VLLM_PORT / LIVECTL_SGL_PORT.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request

MPATH = os.environ.get("LIVECTL_TEST_MODEL", "google/gemma-4-E4B-it")
ADIR = os.environ.get("LIVECTL_TEST_ADAPTERS", "./adapters")
PORT = {"vllm": int(os.environ.get("LIVECTL_VLLM_PORT", 8100)), "sgl": int(os.environ.get("LIVECTL_SGL_PORT", 8200))}


def adapter(name):
    return f"{ADIR}/qe_full_{name}.safetensors"


def http(method, url, body=None, timeout=600):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw.decode(errors="replace")[:800]


_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MPATH)
    return _tok


def chat_ids(prompt):
    ids = tokenizer().apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                          add_generation_prompt=True, enable_thinking=False)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


class Client:
    def __init__(self, eng, port=None):
        self.eng = eng
        self.base = f"http://127.0.0.1:{port or PORT[eng]}"

    # ---- livectl routes ----
    def lc(self, method, path, body=None):
        return http(method, self.base + "/livectl" + path, body)

    def register(self, spec):
        st, r = self.lc("POST", "/profiles", spec)
        if st != 200:
            raise RuntimeError(f"register {spec.get('name')}: {st} {r}")
        return r

    def unregister(self, name):
        return self.lc("DELETE", f"/profiles/{name}")

    def control(self, lc_id, **s):
        return self.lc("POST", "/control", {"id": lc_id, "set": s})

    def status(self):
        return self.lc("GET", "/status")[1]

    def trace(self, tag):
        st, r = self.lc("GET", f"/requests/{tag}?raw=1")
        return r if st == 200 else None

    # ---- generation ----
    def _extra(self, profile, tag, control, extra=None):
        x = {}
        for k, v in (extra or {}).items():
            # vllm_xargs / custom_params only carry scalars and flat lists: structured values go as JSON text
            if isinstance(v, dict) or (isinstance(v, list) and v and isinstance(v[0], dict)):
                v = json.dumps(v)
            x[k] = v
        if profile:
            x["lc_profile"] = profile
        if tag:
            x["lc_id"] = tag
        if control:
            x["lc_control"] = 1
        return x

    def _one_vllm(self, ids, max_tokens, x, logprobs, ignore_eos, salt, min_tokens=0):
        body = {"model": "g4", "prompt": ids, "max_tokens": max_tokens, "temperature": 0, "seed": 42,
                "skip_special_tokens": False, "return_token_ids": True}
        if x:
            body["vllm_xargs"] = x
        if logprobs:
            body.update(logprobs=logprobs, return_tokens_as_token_ids=True)
        if ignore_eos:
            body["ignore_eos"] = True
        if salt:
            body["cache_salt"] = salt
        t = time.time()
        st, r = http("POST", self.base + "/v1/completions", body)
        row = {"status": st, "elapsed_s": round(time.time() - t, 4)}
        if st != 200:
            row.update(error=r, text="", token_ids=[], finish_reason="error", logprobs=None)
            return row
        c = r["choices"][0]
        lps = None
        if logprobs and c.get("logprobs"):
            lps = [{int(k.split(":")[1]): float(v) for k, v in step.items()} for step in c["logprobs"]["top_logprobs"]]
        det = (r.get("usage") or {}).get("prompt_tokens_details") or {}
        row.update(text=c.get("text") or "", token_ids=c.get("token_ids") or [], finish_reason=c.get("finish_reason"),
                   stop_reason=c.get("stop_reason"), logprobs=lps, cached_tokens=det.get("cached_tokens"),
                   prompt_tokens=(r.get("usage") or {}).get("prompt_tokens"))
        return row

    def _sgl_body(self, ids, max_tokens, x, logprobs, ignore_eos, salt):
        sp = {"temperature": 0.0, "max_new_tokens": max_tokens, "skip_special_tokens": False}
        if ignore_eos:
            sp["ignore_eos"] = True
        if x:
            sp["custom_params"] = x
        return sp

    def _sgl_row(self, st, o, logprobs, t):
        row = {"status": st, "elapsed_s": round(time.time() - t, 4)}
        if st != 200 or not isinstance(o, dict) or "meta_info" not in o:
            row.update(error=o, text="", token_ids=[], finish_reason="error", logprobs=None)
            return row
        mi = o["meta_info"]
        fr = mi.get("finish_reason") or {}
        lps = None
        if logprobs:
            lps = [{int(t_[1]): float(t_[0]) for t_ in step} for step in (mi.get("output_top_logprobs") or [])]
        row.update(text=o.get("text") or "", token_ids=[int(x) for x in (o.get("output_ids") or [])],
                   finish_reason=fr.get("type") if isinstance(fr, dict) else fr, stop_reason=fr.get("matched") if isinstance(fr, dict) else None,
                   logprobs=lps, cached_tokens=mi.get("cached_tokens"), prompt_tokens=mi.get("prompt_tokens"))
        if isinstance(fr, dict) and fr.get("type") == "abort":
            row["error"] = fr
        return row

    def _one_sgl(self, ids, max_tokens, x, logprobs, ignore_eos, salt):
        body = {"input_ids": ids, "sampling_params": self._sgl_body(ids, max_tokens, x, logprobs, ignore_eos, salt)}
        if logprobs:
            body.update(return_logprob=True, top_logprobs_num=logprobs)
        if salt:
            body["extra_key"] = salt
        t = time.time()
        st, o = http("POST", self.base + "/generate", body)
        return self._sgl_row(st, o, logprobs, t)

    def one(self, ids, max_tokens, profile=None, tag=None, control=False, logprobs=None, ignore_eos=False, salt=None,
            extra=None):
        x = self._extra(profile, tag, control, extra)
        f = self._one_vllm if self.eng == "vllm" else self._one_sgl
        row = f(ids, max_tokens, x, logprobs, ignore_eos, salt)
        if tag:
            self._attach(row, tag)
        return row

    def _attach(self, row, tag):
        tr = self.trace(tag)
        if tr is None:
            return
        row.update(trace=[(x[1], x[2]) for x in tr["trace"]], inject=[x[3] for x in tr["trace"]],
                   rules_on=[x[4] for x in tr["trace"]], coef=[x[5] for x in tr["trace"]],
                   extra=[(x[6] if len(x) > 6 else {}) for x in tr["trace"]],
                   blocked=tr["blocked"], block_step=tr["block_step"], block_by=tr["block_by"], steps=tr["steps"],
                   failed=tr["failed"], events=tr["events"], adaptive_loop=tr.get("adaptive_loop"),
                   captured=tr.get("captured"), captured_steps=tr.get("captured_steps"),
                   loops=tr.get("loops"))

    def gen(self, id_lists, max_tokens, profiles=None, tags=None, logprobs=None, ignore_eos=False, mode="single",
            control=False, cold=False, extras=None):
        """cold=True gives every request a one-off cache namespace so nothing is served from the prefix cache
        (needed when two runs must compute exactly the same thing)."""
        n = len(id_lists)
        extras = extras if isinstance(extras, (list, tuple)) else [extras] * n
        profiles = profiles if isinstance(profiles, (list, tuple)) else [profiles] * n
        tags = tags if tags is not None else [None] * n
        salts = [f"cold-{time.time_ns()}-{i}" if cold else None for i in range(n)]
        if mode == "single":
            return [self.one(id_lists[i], max_tokens, profiles[i], tags[i], control, logprobs, ignore_eos, salts[i],
                             extras[i]) for i in range(n)]
        if mode == "batch" and self.eng == "sgl":
            # SGLang /generate takes several inputs with per-input sampling_params: the batch is always the same
            sps = [self._sgl_body(id_lists[i], max_tokens, self._extra(profiles[i], tags[i], control, extras[i]), logprobs, ignore_eos, None)
                   for i in range(n)]
            body = {"input_ids": id_lists, "sampling_params": sps}
            if logprobs:
                body.update(return_logprob=True, top_logprobs_num=logprobs)
            if cold:
                body["extra_key"] = salts
            t = time.time()
            st, o = http("POST", self.base + "/generate", body)
            if st != 200 or not isinstance(o, list):
                raise RuntimeError(f"batch generate: {st} {str(o)[:300]}")
            rows = [self._sgl_row(st, x, logprobs, t) for x in o]
            for i in range(n):
                if tags[i]:
                    self._attach(rows[i], tags[i])
            return rows
        rows = [None] * n

        def work(i):
            rows[i] = self.one(id_lists[i], max_tokens, profiles[i], tags[i], control, logprobs, ignore_eos, salts[i],
                               extras[i])
        th = [threading.Thread(target=work, args=(i,)) for i in range(n)]
        for t_ in th:
            t_.start()
        for t_ in th:
            t_.join()
        return rows

    # ---- streaming (for the live-control tests) ----
    def stream(self, ids, max_tokens, profile=None, tag=None, control=False, ignore_eos=False, on_token=None):
        """Calls on_token(count, text so far) for every arriving token.  Returns (text, arrival times, error)."""
        x = self._extra(profile, tag, control)
        if self.eng == "vllm":
            body = {"model": "g4", "prompt": ids, "max_tokens": max_tokens, "temperature": 0, "seed": 42, "stream": True,
                    "skip_special_tokens": False}
            if x:
                body["vllm_xargs"] = x
            if ignore_eos:
                body["ignore_eos"] = True
            url = self.base + "/v1/completions"
        else:
            body = {"input_ids": ids, "stream": True,
                    "sampling_params": self._sgl_body(ids, max_tokens, x, None, ignore_eos, None)}
            url = self.base + "/generate"
        req = urllib.request.Request(url, method="POST", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        text, times, err, k = "", [], None, 0
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                for line in r:
                    line = line.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    d = line[5:].strip()
                    if d == "[DONE]":
                        break
                    o = json.loads(d)
                    if "error" in o or o.get("object") == "error":
                        err = o
                        break
                    if self.eng == "vllm":
                        piece = o["choices"][0].get("text") or ""
                        text += piece
                    else:
                        text = o.get("text", text)
                    times.append(time.time())
                    k += 1
                    if on_token:
                        on_token(k, text)
        except urllib.error.HTTPError as e:
            err = {"status": e.code, "body": e.read().decode(errors="replace")[:500]}
        return text, times, err


def kl_topk(p, q, floor=1e-6):
    import math
    keys = set(p) | set(q)
    if not keys:
        return None
    P = {k: math.exp(p[k]) if k in p else floor for k in keys}
    Q = {k: math.exp(q[k]) if k in q else floor for k in keys}
    sp, sq = sum(P.values()), sum(Q.values())
    return sum((P[k] / sp) * math.log((P[k] / sp) / (Q[k] / sq)) for k in keys)


def first_diff(a, b):
    """First step at which the per-step log-prob tables of two runs differ (None if they never do)."""
    for k in range(min(len(a), len(b))):
        if a[k] != b[k]:
            return k
    return None


class OfflineVllm:
    """The vLLM offline engine (class LLM) with the same plugin.  One generate() call can carry a different
    profile per prompt, so the batch composition is identical every time (over HTTP the arrival order changes
    it).  Control calls use collective_rpc as usual."""
    eng = "vllm"

    def __init__(self, **kw):
        from vllm import LLM
        args = dict(model=MPATH, dtype="bfloat16", gpu_memory_utilization=0.6, max_model_len=2048, seed=42,
                    enforce_eager=True, compilation_config=0, limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0})
        args.update(kw)
        self.llm = LLM(**args)

    def rpc(self, payload):
        res = self.llm.collective_rpc("livectl_rpc", args=(json.dumps(payload, ensure_ascii=False),))
        return [json.loads(r) for r in res]

    def register(self, spec):
        r = self.rpc({"op": "register", "spec": spec})[0]
        if not r.get("ok"):
            raise RuntimeError(str(r))
        return r["result"]

    def status(self):
        return {"workers": [r["result"] for r in self.rpc({"op": "status"})]}

    def trace(self, tag):
        r = self.rpc({"op": "trace", "id": tag, "cursor": 0})[0]["result"]
        return r if r.get("found", True) else None

    _attach = Client._attach

    def gen(self, id_lists, max_tokens, profiles=None, tags=None, logprobs=None, ignore_eos=False, mode="batch",
            control=False, cold=False, extras=None):
        from vllm import SamplingParams
        n = len(id_lists)
        extras = extras if isinstance(extras, (list, tuple)) else [extras] * n
        profiles = profiles if isinstance(profiles, (list, tuple)) else [profiles] * n
        tags = tags if tags is not None else [None] * n
        sps = []
        for i in range(n):
            x = Client._extra(self, profiles[i], tags[i], control, extras[i])
            sps.append(SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=logprobs, seed=42,
                                      ignore_eos=ignore_eos, skip_special_tokens=False, extra_args=x or None))
        t = time.time()
        prompts = [{"prompt_token_ids": [int(t_) for t_ in x]} for x in id_lists]
        if cold:
            for i, pr in enumerate(prompts):
                pr["cache_salt"] = f"cold-{time.time_ns()}-{i}"
        outs = self.llm.generate(prompts, sps, use_tqdm=False)
        rows = []
        for i, o in enumerate(outs):
            c = o.outputs[0]
            lps = None
            if c.logprobs:
                lps = [{int(t_): float(lp.logprob) for t_, lp in step.items()} for step in c.logprobs]
            row = {"status": 200, "elapsed_s": round(time.time() - t, 4), "text": c.text or "",
                   "token_ids": [int(t_) for t_ in c.token_ids], "finish_reason": c.finish_reason, "logprobs": lps,
                   "cached_tokens": getattr(o, "num_cached_tokens", None)}
            if tags[i]:
                self._attach(row, tags[i])
            rows.append(row)
        return rows
