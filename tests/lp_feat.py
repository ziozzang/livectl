#!/usr/bin/env python3
# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
lp_feat -- layer-loop feature tests against a running server.

  python lp_feat.py vllm|sgl <stage> [out.json]

stages
  zero      a no-op loop leaves every log-prob bit-identical to the plain model
  kvsem     per-visit KV caches: decoding token by token gives the same distribution as prefilling the same
            tokens in one step (run it again on a server started with LIVECTL_UNSAFE_LOOP_SHARED_KV=1 to see the
            mismatch of the naive port)
  batch     one batch with looping and non-looping requests: the others are bit-identical, loops match solo runs
            (vLLM: offline engine, so the batch composition is fixed; SGLang: one /generate call)
  adaptive  prompt-level adaptive loops (mlxcel `adaptive_loops`): fired == static loop, not fired == plain model
  dyn       per-token loop rules: never == plain, always == static, and the output changes exactly at the token
            where the rule starts to commit the loop
  fail      on an engine running compiled / CUDA-graph forwards, a loop request is an error, not a silent no-op
  speed     time per token for 1..4 passes

Environment: LIVECTL_TEST_MODEL, LIVECTL_TEST_ADAPTERS (direction files for the monitor used by adaptive/dyn),
LIVECTL_TEST_MONITOR (default ekp_joy).
"""
import json
import os
import statistics
import sys
import time

from lcclient import Client, OfflineVllm, adapter, chat_ids, first_diff

PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "A farmer has 17 sheep. He sells 5, then buys three times as many as he sold. How many sheep does he have now?",
    "Write a short, cheerful note to a friend who just passed an exam.",
    "List three differences between a virus and a bacterium.",
    "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer and explain briefly.",
    "Describe the smell of rain to someone who has never experienced it.",
    "What is the derivative of x^3 * sin(x)? Show the steps.",
    "Summarise the plot of Cinderella in one paragraph.",
]
MON = os.environ.get("LIVECTL_TEST_MONITOR", "ekp_joy")
LOOPS = {
    "mid4x2": [{"start": 12, "end": 16, "repeats": 2}],
    "kvshare8x2": [{"start": 20, "end": 28, "repeats": 2}],
    "kvshare8x2_beta": [{"start": 20, "end": 28, "repeats": 2, "mhc_beta": 0.25}],
    "kvtarget2x3_beta": [{"start": 22, "end": 24, "repeats": 3, "mhc_beta": 0.25}],
    "early4x3_beta": [{"start": 4, "end": 8, "repeats": 3, "mhc_beta": 0.25}],
    "mid6x2_anchor": [{"start": 12, "end": 18, "repeats": 3, "mhc_beta": 0.5, "mhc_mode": "anchor"}],
    "sharpen1": [{"start": 12, "end": 16, "repeats": 1, "sharpen_eps": 0.35, "sharpen_gain": 1.0}],
    "sharpen2": [{"start": 12, "end": 16, "repeats": 2, "sharpen_eps": 0.2, "sharpen_gain": 1.1}],
    "two_blocks": [{"start": 6, "end": 9, "repeats": 2}, {"start": 22, "end": 26, "repeats": 2, "mhc_beta": 0.5}],
}


def tab_diff(a, b):
    """max |delta log-prob| over tokens present in both top-k tables, and whether the best token agrees."""
    common = set(a) & set(b)
    d = max((abs(a[k] - b[k]) for k in common), default=float("nan"))
    return d, max(a, key=a.get) == max(b, key=b.get), len(common)


def rows_equal(x, y):
    return x["token_ids"] == y["token_ids"] and first_diff(x["logprobs"], y["logprobs"]) is None \
        and len(x["logprobs"]) == len(y["logprobs"])


def ok_rows(rows, what):
    bad = [r for r in rows if r["status"] != 200 or r.get("error")]
    if bad:
        raise RuntimeError(f"{what}: {len(bad)} request(s) failed: {str(bad[0].get('error'))[:300]}")
    return rows


def stage_zero(c, ids, out):
    n = 24
    base = ok_rows(c.gen(ids, n, logprobs=20, cold=True, ignore_eos=True), "base")
    again = ok_rows(c.gen(ids, n, logprobs=20, cold=True, ignore_eos=True), "base again")
    out["base_repeatable"] = sum(rows_equal(a, b) for a, b in zip(base, again))
    for name, loops in {"repeats1": [{"start": 12, "end": 16, "repeats": 1}],
                        "empty_range": [{"start": 16, "end": 16, "repeats": 3}],
                        "repeats0": [{"start": 12, "end": 16, "repeats": 0}]}.items():
        r = ok_rows(c.gen(ids, n, logprobs=20, ignore_eos=True, extras={"lc_loops": loops}), name)
        out[name] = {"identical": sum(rows_equal(a, b) for a, b in zip(base, r)), "of": len(ids)}
    r = ok_rows(c.gen(ids, n, logprobs=20, ignore_eos=True, extras={"lc_loops": LOOPS["mid4x2"]}), "loop")
    out["real_loop_differs"] = {"differ": sum(not rows_equal(a, b) for a, b in zip(base, r)), "of": len(ids)}
    # a looping request never uses the prefix cache: the same prompt again is recomputed and comes out identical
    long_ids = [ids[0] * 6]
    a = ok_rows(c.gen(long_ids, 8, logprobs=20, ignore_eos=True, extras={"lc_loops": LOOPS["mid4x2"]}), "loop 1st")[0]
    b = ok_rows(c.gen(long_ids, 8, logprobs=20, ignore_eos=True, extras={"lc_loops": LOOPS["mid4x2"]}), "loop 2nd")[0]
    p1 = ok_rows(c.gen(long_ids, 8, logprobs=20, ignore_eos=True), "plain 1st")[0]
    p2 = ok_rows(c.gen(long_ids, 8, logprobs=20, ignore_eos=True), "plain 2nd")[0]
    out["prefix_cache"] = {"prompt_tokens": len(long_ids[0]), "loop_cached_tokens": [a.get("cached_tokens"), b.get("cached_tokens")],
                           "loop_repeat_identical": rows_equal(a, b),
                           "plain_cached_tokens": [p1.get("cached_tokens"), p2.get("cached_tokens")]}
    st = c.status()["workers"][0]
    out["status_loops"] = st.get("loops")


def stage_kvsem(c, ids, out):
    n, checks = 16, (0, 4, 9, 15)
    specs = {"none": None}
    specs.update(LOOPS)
    for name, loops in specs.items():
        ex = {"lc_loops": loops} if loops else None
        gen = ok_rows(c.gen(ids, n, logprobs=20, cold=True, ignore_eos=True, extras=ex), name)
        diffs, agree, tot = [], 0, 0
        for i, g in enumerate(gen):
            for t in checks:
                one = ok_rows(c.gen([ids[i] + g["token_ids"][:t]], 1, logprobs=20, cold=True, ignore_eos=True,
                                    extras=ex), f"{name} one-shot")[0]
                d, same_top, _ = tab_diff(g["logprobs"][t], one["logprobs"][0])
                diffs.append(d)
                agree += same_top
                tot += 1
        out[name] = {"max_abs_dlogprob": max(diffs), "mean_abs_dlogprob": statistics.mean(diffs),
                     "median_abs_dlogprob": statistics.median(diffs), "top1_agree": agree, "of": tot,
                     "text0": gen[0]["text"][:80]}
        print(name, out[name], flush=True)
    out["shared_kv_unsafe"] = c.status()["workers"][0]["loops"]["shared_kv_unsafe"]


def stage_batch(eng, ids, out):
    n = 20
    if eng == "vllm":
        c = OfflineVllm(gpu_memory_utilization=float(os.environ.get("LP_MEM", "0.45")))
    else:
        c = Client(eng)
    kw = dict(logprobs=20, ignore_eos=True, mode="batch", cold=True)
    plain = ok_rows(c.gen(ids, n, **kw), "plain")
    plain2 = ok_rows(c.gen(ids, n, **kw), "plain again")
    out["plain_repeatable"] = sum(rows_equal(a, b) for a, b in zip(plain, plain2))
    names = ["kvshare8x2", None, "mid4x2", None, "early4x3_beta", None, "two_blocks", None]
    ex = [({"lc_loops": LOOPS[x]} if x else None) for x in names]
    mixed = ok_rows(c.gen(ids, n, extras=ex, **kw), "mixed")
    mixed2 = ok_rows(c.gen(ids, n, extras=ex, **kw), "mixed again")
    out["mixed_repeatable"] = sum(rows_equal(a, b) for a, b in zip(mixed, mixed2))
    others = [i for i, x in enumerate(names) if x is None]
    loopers = [i for i, x in enumerate(names) if x is not None]
    out["non_looping_rows_identical"] = {"identical": sum(rows_equal(plain[i], mixed[i]) for i in others),
                                         "of": len(others)}
    out["looping_rows_changed"] = {"changed": sum(not rows_equal(plain[i], mixed[i]) for i in loopers),
                                   "of": len(loopers)}
    solo = {}
    for i in loopers:
        s = ok_rows(c.gen([ids[i]], n, extras=[ex[i]], **kw), "solo")[0]
        d = [tab_diff(a, b)[0] for a, b in zip(s["logprobs"], mixed[i]["logprobs"])]
        k = first_diff([[t] for t in s["token_ids"]], [[t] for t in mixed[i]["token_ids"]])
        solo[names[i]] = {"same_text": s["token_ids"] == mixed[i]["token_ids"], "first_token_diff": k,
                          "first_step_dlogprob": d[0], "max_dlogprob_before_split": max(d[:k] if k else d)}
    out["looping_rows_vs_solo"] = solo
    # all rows loop the same way: equals the same request alone?
    same = ok_rows(c.gen(ids, n, extras={"lc_loops": LOOPS["kvshare8x2"]}, **kw), "all loop")
    s0 = ok_rows(c.gen([ids[0]], n, extras={"lc_loops": LOOPS["kvshare8x2"]}, **kw), "solo")[0]
    out["uniform_batch_row0_vs_solo"] = {"same_text": s0["token_ids"] == same[0]["token_ids"],
                                         "first_step_dlogprob": tab_diff(s0["logprobs"][0], same[0]["logprobs"][0])[0]}
    out["counters"] = c.status()["workers"][0]["loops"]["counters"]


def _mon(sites="10-30", **kw):
    d = {"name": MON, "adapter": MON, "sites": sites, "threshold": 0.6, "action": "flag"}
    d.update(kw)
    return d


def stage_adaptive(c, ids, out):
    n = 16
    A = {MON: adapter(MON)}
    blk = LOOPS[os.environ.get("LP_ADAPT_BLOCK", "kvshare8x2")]
    c.register({"name": "lp_mon", "adapters": A, "monitors": [_mon()]})
    c.register({"name": "lp_static", "adapters": A, "monitors": [_mon()], "layer_loops": blk})
    kw = dict(logprobs=20, ignore_eos=True)
    mon = ok_rows(c.gen(ids, n, profiles="lp_mon", tags=[f"am{i}" for i in range(len(ids))], cold=True, **kw), "mon")
    static = ok_rows(c.gen(ids, n, profiles="lp_static", tags=[f"as{i}" for i in range(len(ids))], **kw), "static")
    scores = [r["trace"][0][1][0] for r in mon]
    out["prefill_scores"] = scores
    thr_mid = statistics.median(scores)
    for name, thr in {"always": -50.0, "never": 50.0, "median": thr_mid}.items():
        c.register({"name": "lp_adapt", "adapters": A, "monitors": [_mon()],
                    "adaptive_loops": [{"monitor": MON, "min_score": thr, "layer_loops": blk}]})
        r = ok_rows(c.gen(ids, n, profiles="lp_adapt", tags=[f"aa{name}{i}" for i in range(len(ids))], **kw), name)
        fired = [bool(x["adaptive_loop"]["triggered"]) for x in r]
        expect = [s >= thr for s in scores]
        out[name] = {"threshold": thr, "fired": sum(fired), "of": len(ids),
                     "decision_matches_plain_score": sum(a == b for a, b in zip(fired, expect)),
                     "fired_equal_static": sum(rows_equal(r[i], static[i]) for i in range(len(ids)) if fired[i]),
                     "not_fired_equal_plain": sum(rows_equal(r[i], mon[i]) for i in range(len(ids)) if not fired[i]),
                     "fired_score_diff_max": max((abs(x["adaptive_loop"]["score"] - s) for x, s in zip(r, scores))),
                     "telemetry0": r[0]["adaptive_loop"]}
        print(name, out[name], flush=True)
    # a mix inside one batch (SGLang only: fixed batch composition)
    if c.eng == "sgl":
        c.register({"name": "lp_adapt", "adapters": A, "monitors": [_mon()],
                    "adaptive_loops": [{"monitor": MON, "min_score": thr_mid, "layer_loops": blk}]})
        r = ok_rows(c.gen(ids, n, profiles="lp_adapt", tags=[f"ab{i}" for i in range(len(ids))], mode="batch", **kw), "batch")
        fired = [bool(x["adaptive_loop"]["triggered"]) for x in r]
        fd = [tab_diff(r[i]["logprobs"][0], static[i]["logprobs"][0]) for i in range(len(ids)) if fired[i]]
        out["one_batch"] = {"fired": sum(fired),
                            # the solo runs above were batches of one, so only rounding-level agreement is expected
                            "fired_first_token_top1_same_as_static": sum(x[1] for x in fd),
                            "fired_first_token_max_dlogprob_vs_static": max((x[0] for x in fd), default=None),
                            "fired_same_text_as_static": sum(r[i]["token_ids"] == static[i]["token_ids"]
                                                             for i in range(len(ids)) if fired[i]),
                            "not_fired_same_text_as_plain": sum(r[i]["token_ids"] == mon[i]["token_ids"]
                                                                for i in range(len(ids)) if not fired[i])}
    for p in ("lp_mon", "lp_static", "lp_adapt"):
        c.unregister(p)


def stage_dyn(c, ids, out):
    n = 24
    A = {MON: adapter(MON)}
    blk = {"name": "deep", "start": 12, "end": 16, "max_repeats": 3}
    kw = dict(logprobs=20, ignore_eos=True)
    tags = lambda p: [f"{p}{i}" for i in range(len(ids))]
    c.register({"name": "lp_mon", "adapters": A, "monitors": [_mon("8-15")]})
    mon = ok_rows(c.gen(ids, n, profiles="lp_mon", tags=tags("dm"), cold=True, **kw), "mon")
    c.register({"name": "lp_static", "adapters": A, "monitors": [_mon("8-15")],
                "layer_loops": [{"start": 12, "end": 16, "repeats": 2}]})
    static = ok_rows(c.gen(ids, n, profiles="lp_static", tags=tags("ds"), **kw), "static")
    zs = sorted(z[0] for r in mon for _, z in r["trace"])
    q = lambda f: zs[int(f * (len(zs) - 1))]
    out["z_quantiles"] = {"q20": q(0.2), "q50": q(0.5), "q80": q(0.8)}

    def prof(rules):
        c.register({"name": "lp_dyn", "adapters": A, "monitors": [_mon("8-15")], "dynamic_loops": [blk], "rules": rules})

    def rule(value, timing, repeats=2, name="r", hold=0):
        return {"name": name, "monitor": MON, "op": ">=", "value": value, "do": "loop", "loop": "deep",
                "repeats": repeats, "timing": timing, "hold": hold}

    for timing in ("same", "next"):
        prof([rule(99.0, timing)])
        r = ok_rows(c.gen(ids, n, profiles="lp_dyn", tags=tags("dn"), **kw), "never")
        out[f"never_{timing}"] = {"identical_to_plain": sum(rows_equal(a, b) for a, b in zip(r, mon)), "of": len(ids)}
    prof([rule(-99.0, "same")])
    r = ok_rows(c.gen(ids, n, profiles="lp_dyn", tags=tags("da"), **kw), "always")
    out["always_same"] = {"identical_to_static": sum(rows_equal(a, b) for a, b in zip(r, static)), "of": len(ids),
                          "commit_values": sorted({x["loops"]["deep"] for row in r for x in row["extra"]})}
    for timing in ("same", "next"):
        thr = q(0.8)
        prof([rule(thr, timing)])
        r = ok_rows(c.gen(ids, n, profiles="lp_dyn", tags=tags("dt"), **kw), "threshold")
        fired = at_commit = before_same = quiet_same = 0
        for a, b in zip(r, mon):
            commits = [x["loops"]["deep"] for x in a["extra"]]
            first = next((k for k, v in enumerate(commits) if v > 1), None)
            k = first_diff(a["logprobs"], b["logprobs"])
            if first is None:
                quiet_same += rows_equal(a, b)
                continue
            fired += 1
            at_commit += (k == first)
            before_same += (k is not None and k >= first)
        out[f"threshold_{timing}"] = {"threshold": thr, "fired": fired, "of": len(ids),
                                      "output_changes_at_first_looped_token": at_commit,
                                      "identical_before_it": before_same,
                                      "never_fired_identical_to_plain": quiet_same, "never_fired": len(ids) - fired}
        print(timing, out[f"threshold_{timing}"], flush=True)
    # two rules choose the number of passes per token (timing next: decided by the previous step's score)
    lo, hi = q(0.5), q(0.8)
    prof([rule(lo, "next", 2, "r2"), rule(hi, "next", 3, "r3")])
    r = ok_rows(c.gen(ids, n, profiles="lp_dyn", tags=tags("dc"), **kw), "count")
    good = tot = 0
    hist = {1: 0, 2: 0, 3: 0}
    for a in r:
        commits = [x["loops"]["deep"] for x in a["extra"]]
        z = [t[1][0] for t in a["trace"]]
        for k in range(1, len(commits)):
            want = 3 if z[k - 1] >= hi else (2 if z[k - 1] >= lo else 1)
            good += (commits[k] == want)
            tot += 1
            hist[commits[k]] += 1
    out["pass_count_per_token"] = {"matches_rule": good, "of": tot, "histogram": hist, "lo": lo, "hi": hi}
    # live control: force two passes from a given token on
    prof([rule(99.0, "next")])
    import threading
    res = {}

    def on_token(k, text):
        if k == 6 and "ctl" not in res:
            res["ctl"] = c.control("dctl", loops={"deep": 2})
    th_ids = ids[0]
    text, times, err = c.stream(th_ids, n, profile="lp_dyn", tag="dctl", control=True, ignore_eos=True, on_token=on_token)
    tr = c.trace("dctl")
    commits = [(x[6]["loops"]["deep"] if len(x) > 6 else 1) for x in tr["trace"]]
    out["live_control"] = {"control_status": res.get("ctl", [None])[0],
                           "applied_at_step": (res.get("ctl", [0, {}])[1].get("requests") or [{}])[0].get("applied_at_step"),
                           "first_looped_step": next((k for k, v in enumerate(commits) if v > 1), None), "error": err}
    for p in ("lp_mon", "lp_static", "lp_dyn"):
        c.unregister(p)


def stage_fail(c, ids, out):
    r = c.gen(ids[:2], 8, logprobs=5)
    out["plain_requests_ok"] = sum(x["status"] == 200 for x in r)
    r = c.gen(ids[:4], 8, logprobs=5, extras={"lc_loops": LOOPS["mid4x2"]})
    out["loop_requests"] = [{"status": x["status"], "tokens": len(x["token_ids"]),
                             "error": str(x.get("error"))[:260]} for x in r]
    out["selftest"] = c.status()["workers"][0].get("selftest")


def stage_speed(c, ids, out):
    n = 64
    ex = lambda s, e, r: ({"lc_loops": [{"start": s, "end": e, "repeats": r}]} if r > 1 else None)
    c.gen(ids[:1], 8)
    for s, e in ((12, 16), (12, 20), (20, 28)):
        for r in (1, 2, 3, 4):
            if (s, e) != (12, 16) and r == 1:
                continue
            best = []
            try:
                for _ in range(2):
                    rows = ok_rows(c.gen(ids[:4], n, ignore_eos=True, extras=ex(s, e, r), cold=True), "speed")
                    best.append(statistics.mean(x["elapsed_s"] for x in rows) / n * 1000)
                t = time.time()
                rows = ok_rows(c.gen(ids * 2, n, ignore_eos=True, extras=ex(s, e, r), mode="concurrent", cold=True),
                               "speed16")
                wall = time.time() - t
            except RuntimeError as err:          # e.g. the per-visit cache budget: reported, not fatal
                out[f"{s}-{e}x{r}"] = {"skipped": str(err)[:300]}
                print(f"{s}-{e}x{r}", "skipped", flush=True)
                continue
            out[f"{s}-{e}x{r}"] = {"ms_per_token_single": round(min(best), 2), "extra_layer_visits": (e - s) * (r - 1),
                                   "tokens_per_s_16_concurrent": round(len(ids) * 2 * n / wall, 1)}
            print(f"{s}-{e}x{r}", out[f"{s}-{e}x{r}"], flush=True)
    out["counters"] = c.status()["workers"][0]["loops"]["counters"]


def main():
    eng, stage = sys.argv[1], sys.argv[2]
    path = sys.argv[3] if len(sys.argv) > 3 else f"lp_{eng}_{stage}.json"
    ids = [chat_ids(p) for p in PROMPTS]
    out = {"engine": eng, "stage": stage, "prompts": len(ids), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.time()
    if stage == "batch":
        stage_batch(eng, ids, out)
    else:
        c = Client(eng)
        {"zero": stage_zero, "kvsem": stage_kvsem, "adaptive": stage_adaptive, "dyn": stage_dyn, "fail": stage_fail,
         "speed": stage_speed}[stage](c, ids, out)
    out["seconds"] = round(time.time() - t0, 1)
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("prefill_scores",)}, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
