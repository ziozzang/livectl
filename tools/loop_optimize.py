#!/usr/bin/env python3
# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
loop_optimize -- find which block of layers to repeat, and how often, by measuring.

A client-side port of mlxcel's `POST /v1/special/scan/loop_optimize` ("automatic loop engineering").  It only
uses the HTTP API of a running vLLM or SGLang server with the livectl plugin:

  stage 1 (screening, no loop)   capture the last-token MLP-branch activation of every layer for "reasoning"
                                 prompts and for simple control prompts (request option `lc_capture`).  Per layer:
                                 continuity with the previous layer, reasoning-vs-simple separation (SNR), relative
                                 update size -> a loopability score.  Rank candidate blocks, keep a diverse top-N.
  stage 2 (causal)               for the plain model and for every candidate loop (`lc_loops`):
                                 teacher-force the expected answer (`lc_force`) and read the mean log-prob of the
                                 answer tokens and the entropy of the first answer token; on the control prompts read
                                 the KL divergence of the next-token distribution against the plain model
                                 (`lc_ref_store` / `lc_ref_kl`).
  result                         candidates sorted by  lift / extra_layers - 0.10 * retain_kl  among those whose
                                 retain KL is within the guard; optionally mounted as a profile.

Formulas, defaults, candidate generation and rounding follow mlxcel (src/special/scanner.rs,
`execute_loop_optimize`).  One difference: mlxcel scores the answer with a single full-sequence forward pass, this
tool decodes it token by token through the engine (the two agree up to floating-point rounding when per-visit KV
caches are right, which tests/lp_feat.py kvsem checks).

  python loop_optimize.py vllm --out result.json [--widths 4,6,8] [--repeats 2] [--betas 0.25,0.5]
                               [--top 10] [--max-kl 1.0] [--pairs pairs.json] [--simple simple.json]
                               [--mount NAME] [--candidates "12-16x2,20-26x2:0.25"]
"""
import argparse
import base64
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from lcclient import Client, tokenizer  # noqa: E402

# mlxcel's built-in evaluation set (multi-step reasoning with a short answer; mostly Korean), kept verbatim so that
# results are comparable with its /v1/special/scan/loop_optimize.  Use --pairs / --simple for your own.
DEFAULT_PAIRS = [
    ("철수는 사과 17개를 가지고 있었다. 영희에게 5개를 주고, 민수에게 3배 더 많이 사서 합친 뒤, 전체를 4명에게 똑같이 나누면 1인당 몇 개인가? 숫자만 답해라.", "12"),
    ("A는 B보다 크고, C는 D보다 작으며, B는 D보다 크다. 가장 큰 것은 누구인가? 알파벳 한 글자만 답해라.", "A"),
    ("이진 탐색(Binary Search)의 최악 시간 복잡도를 빅오 표기법으로만 답해라.", "O(log n)"),
    ("시장 금리가 급격히 상승할 때 기존 고정금리 채권의 시장 가격은 상승하는가, 하락하는가? 한 단어로 답해라.", "하락"),
    ("5명이 일렬로 설 때 A와 B가 반드시 이웃하여 서는 경우의 수는 몇 가지인가? 숫자만 답해라.", "48"),
    ("If 3 machines make 3 widgets in 3 minutes, how many minutes does it take 100 machines to make 100 widgets? Reply with the number only.", "3"),
]
DEFAULT_SIMPLE = [
    "2 + 2는 얼마인가요?",
    "대한민국의 수도는 어디인가요?",
    "오늘 서울 날씨를 한 문장으로 표현해줘.",
    "파이썬에서 리스트를 정렬하는 함수를 알려줘.",
    "물은 섭씨 몇 도에서 끓나요?",
    "What is the capital of France?",
]


def format_prompt(tok, prompt, no_think=True):
    """The scanner's own prompt format (not the chat template) so that tokens match mlxcel exactly."""
    one = lambda s: len(tok(s, add_special_tokens=False)["input_ids"]) == 1
    if one("<|turn>") and one("<turn|>"):
        bos = "<bos>" if one("<bos>") else ""
        if no_think and one("<|channel>") and one("<channel|>"):
            return f"{bos}<|turn>user\n{prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        return f"{bos}<|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    if one("<|im_start|>"):
        if no_think and one("<think>") and one("</think>"):
            return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    if one("<start_of_turn>"):
        bos = "<bos>" if one("<bos>") else ""
        return f"{bos}<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    return f"User: {prompt}\nAssistant:"


def enc(tok, text):
    return [int(x) for x in tok(text, add_special_tokens=False)["input_ids"]]


def cosine(a, b):
    den = math.sqrt(float(a @ a) * float(b @ b))
    return 0.0 if den < 1e-12 else float(a @ b) / den


def r3(x):
    return round(float(x) * 1000.0) / 1000.0


def r4(x):
    return round(float(x) * 10000.0) / 10000.0


class Runner:
    def __init__(self, eng, run_id):
        self.c = Client(eng)
        self.run = run_id
        self.k = 0
        self.requests = 0

    def _tag(self):
        self.k += 1
        return f"lo-{self.run}-{self.k}"

    def _one(self, ids, max_tokens, extra):
        tag = self._tag()
        self.requests += 1
        row = self.c.one(ids, max_tokens, tag=tag, ignore_eos=True, salt=f"lo-{time.time_ns()}", extra=extra)
        if row["status"] != 200 or row.get("error") or row.get("failed"):
            raise RuntimeError(f"request failed: {row.get('error') or row.get('failed')}")
        return row

    def capture(self, ids):
        row = self._one(ids, 1, {"lc_capture": "0-999.mlp"})
        cap = row["captured"]
        return np.frombuffer(base64.b64decode(cap["b64"]), dtype="<f4").reshape(cap["shape"]).astype(np.float64)

    def answer_logp(self, p_ids, a_ids, loops=None):
        """(mean log-prob of the teacher-forced answer tokens, entropy of the first answer token)."""
        a_ids = a_ids[:12]
        ex = {"lc_force": a_ids}
        if loops:
            ex["lc_loops"] = loops
        row = self._one(p_ids, len(a_ids), ex)
        sc = [x.get("score") for x in row["extra"]][:len(a_ids)]
        if len(sc) != len(a_ids) or any(s is None or "logprob" not in s for s in sc):
            raise RuntimeError("the server returned no score for a forced token")
        return sum(s["logprob"] for s in sc) / len(a_ids), sc[0]["entropy"]

    def store_ref(self, ids, name):
        self._one(ids, 1, {"lc_ref_store": name})

    def kl(self, ids, name, loops):
        row = self._one(ids, 1, {"lc_ref_kl": name, "lc_loops": loops})
        sc = row["extra"][0].get("score") or {}
        if "kl" not in sc:
            raise RuntimeError("the server returned no KL (reference missing?)")
        return sc["kl"]


def layer_profile(reas, simp):
    """reas / simp: [prompts, layers, H].  Returns (profile rows, mean reasoning activation per layer)."""
    n_layers = reas.shape[1]
    r_mu, s_mu = reas.mean(0), simp.mean(0)
    r_var = np.maximum((reas ** 2).mean(0) - r_mu ** 2, 0.0)
    s_var = np.maximum((simp ** 2).mean(0) - s_mu ** 2, 0.0)
    prof = []
    for l in range(n_layers):
        d = r_mu[l] - s_mu[l]
        snr = math.sqrt(float(d @ d)) / (math.sqrt(float((r_var[l] + s_var[l]).sum())) + 1e-3)
        if l > 0:
            cont = cosine(r_mu[l - 1], r_mu[l])
            dv = r_mu[l] - r_mu[l - 1]
            upd = math.sqrt(float(dv @ dv)) / (math.sqrt(float(r_mu[l - 1] @ r_mu[l - 1])) + 1e-6)
        else:
            cont, upd = 0.0, 1.0
        frac = l / max(n_layers, 1)
        prior = 0.35 if (frac < 0.15 or frac > 0.88) else (1.15 if 0.30 <= frac <= 0.75 else 0.85)
        stab = 1.0 / (1.0 + max(upd - 0.5, 0.0))
        score = prior * (0.4 + max(cont, 0.0)) * (0.3 + snr) * stab
        prof.append({"layer": l, "adj_continuity": r3(cont), "reasoning_snr": r3(snr), "update_ratio": r3(upd),
                     "loopability_score": r3(score)})
    return prof, r_mu


def select_candidates(prof, r_mu, widths, repeats, top):
    n = len(prof)
    raw = []
    stride = 4 if n >= 48 else 2
    min_start, max_end = max(n // 10, 2), n - max(n // 12, 2)
    for w in widths:
        if w == 0 or min_start + w > max_end:
            continue
        s = min_start
        while s + w <= max_end:
            e = s + w
            ret = cosine(r_mu[s - 1], r_mu[e - 1])
            snr = sum(x["reasoning_snr"] for x in prof[s:e]) / w
            ml = sum(x["loopability_score"] for x in prof[s:e]) / w
            for r in repeats:
                raw.append((ml * (0.5 + max(ret, 0.0)), s, e, r, ret, snr))
            s += stride
    raw.sort(key=lambda x: -x[0])          # stable, like Rust's sort_by
    limit = min(max(top, 2), 24)
    sel = []
    for _, s, e, r, ret, snr in raw:
        if len(sel) >= limit:
            break
        if not any(pr == r and abs(ps - s) <= 2 and abs(pe - e) <= 2 for ps, pe, pr, _, _ in sel):
            sel.append((s, e, r, ret, snr))
    es = min(2, max(n - 5, 0))
    ee = min(es + 4, n - 1)
    if not any(s <= es + 2 for s, _, _, _, _ in sel) and ee > es:      # one early control block
        sel.append((es, ee, repeats[0], cosine(r_mu[es - 1], r_mu[ee - 1]),
                    sum(x["reasoning_snr"] for x in prof[es:ee]) / (ee - es)))
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["vllm", "sgl"])
    ap.add_argument("--out", default="loop_optimize.json")
    ap.add_argument("--widths", default="4,6,8")
    ap.add_argument("--repeats", default="2")
    ap.add_argument("--betas", default="")
    ap.add_argument("--mode", default=None, help="mhc_mode for the betas: birkhoff (default) or anchor")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--max-kl", type=float, default=1.0)
    ap.add_argument("--pairs", help='JSON file: [{"prompt": ..., "answer": ...}]')
    ap.add_argument("--simple", help="JSON file: [prompt, ...]")
    ap.add_argument("--candidates", help='skip stage-1 selection and evaluate these, e.g. "12-16x2,20-26x2:0.25"')
    ap.add_argument("--mount", help="register the best schedule as a profile with this name")
    ap.add_argument("--think", action="store_true", help="do not add the no-think prompt suffix")
    a = ap.parse_args()

    t0 = time.time()
    tok = tokenizer()
    pairs = [(p["prompt"], p["answer"]) for p in json.load(open(a.pairs))] if a.pairs else DEFAULT_PAIRS
    simple = json.load(open(a.simple)) if a.simple else DEFAULT_SIMPLE
    P = [enc(tok, format_prompt(tok, p, not a.think)) for p, _ in pairs]
    A = [enc(tok, ans) for _, ans in pairs]
    S = [enc(tok, format_prompt(tok, s, not a.think)) for s in simple]
    if any(not x for x in A):
        raise SystemExit("an answer encoded to 0 tokens")
    run = Runner(a.engine, f"{os.getpid()}{int(time.time()) % 100000}")

    # ---- stage 1 ----
    reas = np.stack([run.capture(p) for p in P])
    simp = np.stack([run.capture(s) for s in S])
    n_layers = reas.shape[1]
    prof, r_mu = layer_profile(reas, simp)
    repeats = [r for r in (int(x) for x in a.repeats.split(",") if x) if 2 <= r <= 4] or [2]
    widths = [int(x) for x in a.widths.split(",") if x] or [4, 6, 8]
    if a.candidates:
        sel = []
        for c in a.candidates.split(","):
            rng, rest = c.split("x")
            s, e = (int(x) for x in rng.split("-"))
            r = int(rest.split(":")[0])
            sel.append((s, e, r, cosine(r_mu[s - 1], r_mu[e - 1]), sum(x["reasoning_snr"] for x in prof[s:e]) / (e - s),
                        float(rest.split(":")[1]) if ":" in rest else None))
    else:
        sel = [x + (None,) for x in select_candidates(prof, r_mu, widths, repeats, a.top)]
    betas = [b for b in (float(x) for x in a.betas.split(",") if x) if math.isfinite(b) and b > 0]
    beta_grid = [(None if b >= 1.0 - 1e-6 else b) for b in betas] or [None]

    # ---- stage 2: plain model ----
    base = [run.answer_logp(P[i], A[i]) for i in range(len(P))]
    base_lp = sum(x[0] for x in base) / len(base)
    base_ent = sum(x[1] for x in base) / len(base)
    refs = [f"lo:{run.run}:{j}" for j in range(len(S))]
    for j, s in enumerate(S):
        run.store_ref(s, refs[j])

    # ---- stage 2: candidates ----
    results = []
    for s, e, r, ret, snr, fixed_beta in sel:
        for beta in ([fixed_beta] if a.candidates else beta_grid):
            spec = {"start": s, "end": e, "repeats": r}
            if beta is not None:
                spec["mhc_beta"] = beta
                if a.mode:
                    spec["mhc_mode"] = a.mode
            sc = [run.answer_logp(P[i], A[i], [spec]) for i in range(len(P))]
            lp = sum(x[0] for x in sc) / len(sc)
            ent = sum(x[1] for x in sc) / len(sc)
            kl = sum(run.kl(S[j], refs[j], [spec]) for j in range(len(S))) / len(S)
            extra = (e - s) * (r - 1)
            lift = lp - base_lp
            results.append({"start": s, "end": e, "repeats": r, "mhc_beta": beta, "mhc_mode": a.mode if beta else None,
                            "extra_layers": extra, "return_continuity": r3(ret), "mean_reasoning_snr": r3(snr),
                            "reasoning_logp_lift": r4(lift), "retain_kl": r4(kl), "entropy_drop": r4(base_ent - ent),
                            "efficiency_score": r4(lift / max(extra, 1) - 0.10 * max(kl, 0.0)),
                            "passed_kl_guard": kl <= a.max_kl,
                            "per_prompt_lifts": [r4(sc[i][0] - base[i][0]) for i in range(len(P))]})
            print(f"  L{s}..L{e} x{r} beta={beta}: lift={lift:+.4f} kl={kl:.4f} score={results[-1]['efficiency_score']:+.4f}",
                  flush=True)
    results.sort(key=lambda c: (not c["passed_kl_guard"], -c["efficiency_score"]))
    per_prompt = []
    for i, (p, _) in enumerate(pairs):
        ok = [c for c in results if c["passed_kl_guard"]]
        best = max(ok, key=lambda c: c["per_prompt_lifts"][i]) if ok else (results[0] if results else None)
        if best:
            per_prompt.append({"prompt": p[:60], "best_start": best["start"], "best_end": best["end"],
                               "best_repeats": best["repeats"], "best_lift": best["per_prompt_lifts"][i],
                               "retain_kl": best["retain_kl"]})
    best = results[0] if results else None
    sched = []
    if best:
        sched = [{k: best[k] for k in ("start", "end", "repeats", "mhc_beta", "mhc_mode") if best[k] is not None}]
    mounted = None
    if a.mount and sched:
        run.c.register({"name": a.mount, "layer_loops": sched})
        mounted = a.mount
    out = {"engine": a.engine, "num_layers": n_layers, "elapsed_ms": int((time.time() - t0) * 1000),
           "requests": run.requests, "baseline_reasoning_logp": r4(base_lp), "baseline_entropy": r4(base_ent),
           "recommended_zone": (f"L{best['start']}..L{best['end']} (repeats={best['repeats']}"
                                + (f", mhc_beta={best['mhc_beta']:.2f})" if best and best["mhc_beta"] else ")"))
           if best else "none",
           "best_schedule": sched, "best_candidate": best, "mounted_model": mounted, "layer_profile": prof,
           "candidates": results, "per_prompt_best": per_prompt,
           "baseline_per_prompt_logp": [r4(x[0]) for x in base]}
    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("num_layers", "elapsed_ms", "requests", "baseline_reasoning_logp",
                                           "baseline_entropy", "recommended_zone", "best_schedule")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
