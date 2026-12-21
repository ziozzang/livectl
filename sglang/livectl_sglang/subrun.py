# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
livectl_sglang.subrun -- layer loops (and other eager-only features) while SGLang replays its CUDA graphs.

Same design as the vLLM adapter (livectl_vllm.subrun):

1. SGLang runs its own forward pass (CUDA-graph replay, or its eager runner) for the whole batch, untouched.
   Requests without a loop are computed exactly as without livectl.
2. Right after it, before sampling, the requests that need a loop ("sub-batch requests") are computed once more
   on their own: a separate eager forward pass over only their token rows, through the model's own forward and
   livectl's eager controller.  Its next-token logits replace those requests' rows of the batch's logits.
3. The keys/values of the extra visits of a loop are stored in SGLang's own KV pool, at token slots that livectl
   takes from SGLang's allocator for the looping request only (as many as its length needs, one request-table row
   per extra pass).  Nothing is reserved up front, so the KV capacity SGLang reports is unchanged and requests
   without a loop never hold such slots.  The slots go back to the allocator when the request ends.

How a visit reaches its slots.  SGLang's attention reads keys/values through the attention backend's metadata of
the step (`attn_backend.forward_metadata`, built by `init_forward_metadata` from the request-table rows and
lengths) and writes them at `forward_batch.out_cache_loc`.  For every extra pass p the sub-batch is planned a
second time with the pass's request-table rows and slots, giving metadata whose reads and writes address pass p's
slots in every sub-pool (full and sliding-window).  Binding a visit to a layer swaps that metadata and the write
locations in for the duration of the layer call.  A KV-shared layer (Gemma 4) is bound to the pass of the layer
it reads, exactly as in eager mode.

Requests with different loop schedules are run as separate sub-batches.

SGLang internals used here (checked in compat.py): ForwardBatch fields and `dataclasses.replace`,
`RunnerIds.own_plan` / `IterationIds.bind` (write ids of a batch), `attn_backend.init_forward_metadata` and its
`forward_metadata`, `ReqToTokenPool.alloc_rows` / `free_rows` / `write`, the token allocator's `alloc` / `free`,
`forward_context` / `get_forward().scoped`, and `ModelRunner.model_context`.
"""
import contextlib
import dataclasses
import logging
import os
import time

import torch

from livectl_core.loops import LoopError

from .layers import SglLayers

log = logging.getLogger("livectl")

# ForwardBatch fields with one entry per token row / per request; they are cut to the sub-batch.  Everything else
# is either recomputed below, reset, copied as a forward-level flag, or must be unset (else the sub-batch refuses
# to run rather than computing something different from the engine).
PER_TOKEN = ("input_ids", "positions")
PER_SEQ_T = ("req_pool_indices", "seq_lens", "orig_seq_lens", "extend_seq_lens", "extend_prefix_lens")
PER_SEQ_CPU = ("seq_lens_cpu", "req_pool_indices_cpu")
PER_SEQ_LIST = ("extend_prefix_lens_cpu", "extend_seq_lens_cpu", "extend_logprob_start_lens_cpu",
                "extend_is_final_cpu", "lora_ids", "rids")
FLAGS = ("forward_mode", "is_extend_in_batch", "global_forward_mode", "is_prefill_only", "spec_algorithm",
         "contains_last_prefill_chunk", "can_run_decode_cuda_graph", "can_run_dp_draft_cuda_graph",
         "can_run_dp_prefill_cuda_graph", "dp_prefill_cuda_graph_max_prefix_len", "input_ids_from_graph",
         "dp_spec_prefill_coordination_applied", "dp_padding_mode", "attn_tp_sequence_sharded",
         "out_cache_loc_is_physical", "defer_logits_to_eager", "full_prefill_cuda_graph_capture",
         "reuse_dsa_topk_indices", "return_pooled_hidden_states", "eager_mixed_as_extend", "encoder_swa_replay",
         "global_late_layer_tail_graph_compatible", "mm_token_modalities", "attention_kv_len_lower_bound")
RESET = {"residual_stream": None, "return_logprob": False, "top_logprobs_nums": None, "token_ids_logprobs": None,
         "input_candidate_selectors": None, "sampling_info": None, "next_token_logits_buffer": None,
         "aux_hidden_states_buffer": None, "temperature": None, "top_p": None, "forward_metadata_ready": False,
         "forward_metadata_planned_bs": None, "forward_metadata_planned_num_tokens": None,
         "forward_metadata_replan_equivalent": False, "return_hidden_states_before_norm": False,
         "extend_input_logprob_token_ids_gpu": None, "iteration_ids": None, "iteration_cols": None,
         "out_cache_loc_virtual": None, "origin_out_cache_loc": None, "tbo_split_seq_index": None,
         "tbo_children": None, "tbo_parent_token_range": None, "_attn_output": None,
         "global_num_tokens_cpu": None, "global_num_tokens_gpu": None, "global_num_tokens_for_logprob_cpu": None,
         "global_num_tokens_for_logprob_gpu": None, "global_num_token_non_padded": None,
         "global_num_token_non_padded_cpu": None, "global_dp_buffer_len": None, "global_num_tokens_padded_cpu": None,
         "global_late_layer_num_tokens_cpu": None, "original_global_num_tokens_cpu": None,
         "_original_batch_size": None, "_original_forward_mode": None, "_original_num_tokens": None,
         "max_seq_len_override": None, "max_seq_len_host": None, "dp_real_rows_gpu": None,
         "rids_int": None, "bootstrap_room_ids_int": None, "req_all_ids_flat": None, "req_all_ids_lens": None,
         "mixed_prefill_reqs": None, "tbo_padded_len": None, "tbo_parent_dp_offset": None,
         "dp_local_start_pos": None, "dp_local_num_tokens": None}


class SubBatchUnsupported(RuntimeError):
    pass


class PoolFull(LoopError):
    def __init__(self, key):
        super().__init__(f"livectl: SGLang's KV pool has no free slots for the extra visits of loop request {key}; "
                         f"the request is stopped (lower the load or raise --mem-fraction-static)")
        self.key = key


class _Visit:
    """Handle of one extra visit (layer, pass) of a loop.  No memory of its own: pass p's keys/values live in
    the layer's own buffer at the pass-p slots of each looping request."""
    __slots__ = ("layer", "p")

    def __init__(self, layer, p):
        self.layer, self.p = layer, p


class VisitSlots:
    """Request-table rows and KV slots of the extra passes of looping requests, taken from SGLang's own pools."""

    def __init__(self, runner):
        self.rtp = runner.req_to_token_pool
        self.alloc = runner.token_to_kv_pool_allocator
        self.held = {}             # request key -> {"rows": [row per extra pass], "slots": [[tensor]...], "n": int}
        self.peak_tokens = 0
        self.tokens = 0
        ps = int(getattr(self.alloc, "page_size", 1) or 1)
        if ps != 1:
            raise SubBatchUnsupported(f"graph-mode loops need SGLang's page size 1 (this server uses {ps})")

    def ensure(self, key, passes, n):
        """Rows for passes 1 .. passes-1 of `key`, each mapping positions 0 .. n-1 to slots.  False when full."""
        h = self.held.get(key)
        if h is None:
            h = self.held[key] = {"rows": [], "slots": [], "n": 0}
        while len(h["rows"]) < passes - 1:
            rows = self.rtp.alloc_rows(1)
            if not rows:
                return False
            h["rows"].append(int(rows[0]))
            h["slots"].append([])
            if h["n"]:                       # a pass added later (dynamic loop / adaptive) covers the earlier tokens
                if not self._extend(h, len(h["rows"]) - 1, 0, h["n"]):
                    return False
        if n > h["n"]:
            for i in range(len(h["rows"])):
                if not self._extend(h, i, h["n"], n):
                    return False
            h["n"] = n
        return True

    def _extend(self, h, i, a, b):
        idx = self.alloc.alloc(b - a)
        if idx is None:
            return False
        h["slots"][i].append(idx)
        self.rtp.write((h["rows"][i], slice(a, b)), idx.to(self.rtp.req_to_token.dtype))
        self.tokens += b - a
        self.peak_tokens = max(self.peak_tokens, self.tokens)
        return True

    def rows(self, key, p):
        return self.held[key]["rows"][p - 1]

    def release(self, key):
        h = self.held.pop(key, None)
        if not h:
            return
        for sl in h["slots"]:
            for t in sl:
                self.alloc.free(t)
                self.tokens -= int(t.numel())
        if h["rows"]:
            self.rtp.free_rows(h["rows"])


class _Ctx:
    """The metadata of one sub-batch forward: index 0 = the sub-batch itself, p = extra pass p."""
    __slots__ = ("fb", "md", "loc", "virt", "plan", "backends", "cur")

    def use(self, p):
        if self.cur == p:
            return
        for be in self.backends:
            be.forward_metadata = self.md[p][id(be)]
        self.fb.out_cache_loc = self.loc[p]
        self.fb.out_cache_loc_virtual = self.virt[p]
        self.fb.iteration_ids = self.plan[p]
        self.cur = p


class SglPoolLayers(SglLayers):
    """Layer adapter of the eager sub-batch: a visit handle names an extra pass; binding it switches the attention
    metadata and the write locations to that pass for the duration of the layer call."""
    alloc_takes_pass = True

    def __init__(self, model, runner):
        super().__init__(model, runner)
        self.runner = runner
        self.ctx = None
        self._bound = {}

    def cache_bytes(self, L):
        return 0                   # nothing is allocated per plan; see VisitSlots

    def alloc(self, L, p=None):
        if p is None:
            raise RuntimeError("livectl: the SGLang sub-batch needs the pass index of a visit")
        return _Visit(L, p)

    def free(self, handle):
        pass

    def bind(self, L, handle):
        ctx = self.ctx
        if handle is None:
            if self._bound.pop(L, None) is not None and ctx is not None:
                ctx.use(0)
            return
        if ctx is None:
            raise RuntimeError("livectl: a per-visit cache was bound outside a sub-batch forward pass")
        self._bound[L] = handle
        ctx.use(handle.p)

    def restore_all(self):
        self._bound.clear()
        if self.ctx is not None:
            self.ctx.use(0)


def _backends(root):
    """The attention backend objects whose `forward_metadata` a forward pass reads: the runner's backend and the
    backends it delegates to (one level)."""
    out, seen = [], set()

    def add(b):
        if b is not None and id(b) not in seen and hasattr(b, "init_forward_metadata"):
            seen.add(id(b))
            out.append(b)
    add(root)
    for k, v in list(vars(root).items()):
        if isinstance(v, (list, tuple)):
            for x in v:
                if hasattr(x, "init_forward_metadata") and hasattr(x, "forward_metadata"):
                    add(x)
        elif hasattr(v, "init_forward_metadata") and hasattr(v, "forward_metadata"):
            add(v)
    return [b for b in out if hasattr(b, "forward_metadata") or b is root]


_VAR_LEN = ("kv_indices", "aligned_kv_indices")      # metadata index arrays whose length follows the sequence lengths


def _fields(obj):
    if dataclasses.is_dataclass(obj):
        return [f.name for f in dataclasses.fields(obj)]
    return list(getattr(obj, "__struct_fields__", ()))


def _static(obj, cap):
    """A copy of an attention-metadata object whose tensors are new persistent buffers (index arrays of variable
    length get `cap` entries).  Scalars and None are kept."""
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, dict):
        return {k: _static(v, cap) for k, v in obj.items()}
    names = _fields(obj)
    if not names:
        return obj
    vals = {}
    for n in names:
        v = getattr(obj, n)
        if isinstance(v, torch.Tensor) and n in _VAR_LEN:
            b = torch.zeros(max(cap, v.numel()), dtype=v.dtype, device=v.device)
            b[:v.numel()].copy_(v)
            vals[n] = b
        else:
            vals[n] = _static(v, cap)
    if dataclasses.is_dataclass(obj):
        return dataclasses.replace(obj, **vals)
    return type(obj)(**vals)


def _refill(dst, src):
    """Copy this step's metadata `src` into the persistent buffers of `dst` (made by _static).  False when the
    layout differs (shape, None-ness, scalar), i.e. the recorded graph does not fit this step."""
    if isinstance(src, torch.Tensor):
        if not isinstance(dst, torch.Tensor) or dst.dtype != src.dtype:
            return False
        if dst.shape != src.shape:
            return False
        dst.copy_(src)
        return True
    if isinstance(src, dict):
        return isinstance(dst, dict) and set(dst) == set(src) and all(_refill(dst[k], src[k]) for k in src)
    names = _fields(src)
    if not names:
        return dst == src
    for n in names:
        a, b = getattr(dst, n), getattr(src, n)
        if isinstance(b, torch.Tensor) and n in _VAR_LEN:
            if not isinstance(a, torch.Tensor) or b.numel() > a.numel():
                return False
            a[:b.numel()].copy_(b)
        elif not _refill(a, b):
            return False
    return True


class SubRunner:
    """Runs the sub-batch requests of one forward pass through the eager controller `sub` (a livectl Core)."""

    def __init__(self, runner, sub, layers):
        self.runner, self.sub, self.ly = runner, sub, layers
        self.slots = VisitSlots(runner)
        self.counters = {"steps": 0, "subpasses": 0, "rows": 0, "tokens": 0, "pool_full": 0}
        self.ms = 0.0
        self.backends = _backends(runner.attn_backend)
        self._checked = False
        # recorded decode steps of fixed-loop sub-batches (see _graph_key)
        self.use_graphs = os.environ.get("LIVECTL_SUB_GRAPH", "1") != "0" and getattr(
            runner, "lora_manager", None) is None
        self.max_graph_rows = int(os.environ.get("LIVECTL_SUB_GRAPH_ROWS", "8"))
        # tensor parallelism: recording the layers' all-reduces would need SGLang's graph-capture context for its
        # custom all-reduce; untested, so with more than one rank the sub-batch runs eagerly
        tp = int(getattr(runner, "tp_size", 1) or 1)
        if tp > 1 and os.environ.get("LIVECTL_SUB_GRAPH_TP") != "1":
            self.use_graphs = False
        self.graphs, self.seen, self.gpool = {}, {}, None
        self.counters.update({"graph_replays": 0, "graph_captures": 0, "graph_capture_failed": 0,
                              "graph_misfit": 0})
        self._attn_kinds = None

    def describe(self):
        return {"kv": "SGLang's own pool (slots taken per looping request)",
                "backends": [type(b).__name__ for b in self.backends]}

    def release(self, key):
        self.slots.release(key)

    # ---------------------------------------------------------------- per pass ----

    def run(self, fb, logits, rows, groups):
        """fb: the forward batch SGLang just ran; logits: its next-token logits [requests, vocab] (written in place
        for sub-batch requests).  rows: {key: (index in batch, first token row, end, phase, prefix)}; groups:
        [[key]] one sub-batch per schedule.  Returns ([(batch indices, logit ops)], [(key, error)])."""
        t0 = time.perf_counter()
        out, failed = [], []
        if not self._checked:
            self._check(fb)
        for keys in groups:
            keep = []
            for k in keys:
                rs = self.sub.req.get(k)
                b = rows[k][0]
                n = int(fb.seq_lens_cpu[b]) if fb.seq_lens_cpu is not None else int(fb.seq_lens[b])
                if self.slots.ensure(k, self._max_passes(rs), n):
                    keep.append(k)
                else:
                    self.slots.release(k)
                    self.counters["pool_full"] += 1
                    failed.append((k, str(PoolFull(k))))
            if keep:
                try:
                    out.append(self._group(fb, logits, rows, keep))
                except Exception as e:          # fail these requests, keep the server and the other requests
                    self.counters["errors"] = self.counters.get("errors", 0) + 1
                    if self.counters["errors"] <= 3:
                        log.exception("livectl: sub-batch forward failed")
                    msg = f"livectl: the graph-mode loop sub-batch failed ({type(e).__name__}: {e})"
                    failed.extend((k, msg[:600]) for k in keep)
        self.counters["steps"] += 1
        self.ms += 1000.0 * (time.perf_counter() - t0)
        return out, failed

    @staticmethod
    def _max_passes(rs):
        """Passes the request may need: its loops, and for a pending adaptive loop the loops it may promote to."""
        if rs is None:
            return 1
        m = max([rl.repeats for rl in rs.loops] + [1])
        if rs.adaptive_pending:
            for lst in rs.adaptive_rules:
                m = max([m] + [rl.repeats for rl in lst])
        return m

    def _check(self, fb):
        if not dataclasses.is_dataclass(fb):
            raise SubBatchUnsupported("SGLang's ForwardBatch is not a dataclass; graph-mode loops do not support "
                                      "this SGLang version (see compat.md)")
        names = {f.name for f in dataclasses.fields(fb)}
        miss = [k for k in PER_TOKEN + PER_SEQ_T + PER_SEQ_CPU + PER_SEQ_LIST + ("out_cache_loc", "batch_size",
                "seq_lens_sum", "extend_start_loc", "extend_num_tokens", "iteration_ids") if k not in names]
        if miss:
            raise SubBatchUnsupported(f"SGLang's ForwardBatch lacks {miss}; graph-mode loops do not support this "
                                      f"SGLang version (see compat.md)")
        self._fields = names
        self._checked = True

    def _subbatch(self, fb, b_idx, spans):
        """ForwardBatch of the selected requests (b_idx, their token rows spans), not yet planned."""
        dev = fb.input_ids.device
        R = len(b_idx)
        tok = torch.cat([torch.arange(s, e) for s, e in spans]).to(dev, non_blocking=True)
        bi_cpu = torch.tensor(b_idx, dtype=torch.long)
        bi = bi_cpu.to(dev, non_blocking=True)
        ch = {}
        for k in PER_TOKEN:
            v = getattr(fb, k)
            ch[k] = None if v is None else v[tok]
        for k in PER_SEQ_T:
            v = getattr(fb, k)
            ch[k] = None if v is None else v[bi.to(v.device)]
        for k in PER_SEQ_CPU:
            v = getattr(fb, k)
            ch[k] = None if v is None else v[bi_cpu]
        for k in PER_SEQ_LIST:
            v = getattr(fb, k)
            ch[k] = None if v is None else [v[i] for i in b_idx]
        lens = [e - s for s, e in spans]
        T = sum(lens)
        ch["batch_size"] = R
        ch["seq_lens_sum"] = int(ch["seq_lens_cpu"].sum()) if ch.get("seq_lens_cpu") is not None else None
        if fb.forward_mode.is_decode():
            ch["extend_start_loc"] = None
            ch["extend_num_tokens"] = None
        else:
            starts = [0]
            for n in lens[:-1]:
                starts.append(starts[-1] + n)
            ch["extend_start_loc"] = torch.tensor(starts, dtype=fb.extend_start_loc.dtype if
                                                  fb.extend_start_loc is not None else torch.int32).to(dev)
            ch["extend_num_tokens"] = T
        ch["num_token_non_padded"] = torch.tensor(T, dtype=torch.int32, device=dev) if \
            getattr(fb, "num_token_non_padded", None) is not None else None
        # the write window of the sub-batch rows, in the ids the allocator handed out (virtual = what req_to_token
        # stores); the plan below translates it again for this forward
        virt = fb.out_cache_loc_virtual if fb.out_cache_loc_virtual is not None else fb.out_cache_loc
        ch["out_cache_loc"] = virt[tok]
        ch.update(RESET)
        if "capture_hidden_mode" in self._fields and fb.capture_hidden_mode is not None:
            from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
            ch["capture_hidden_mode"] = CaptureHiddenMode.NULL
        bad = []
        for k in self._fields:
            if k in ch or k in FLAGS:
                continue
            v = getattr(fb, k)
            if v is None or v is False or (isinstance(v, (list, tuple, dict)) and not v):
                continue
            if isinstance(v, (list, tuple)) and len(v) == fb.batch_size and all(x is None for x in v):
                ch[k] = [None] * R              # a per-request list with nothing in it (e.g. mm_inputs)
                continue
            bad.append(k)
        if bad:
            raise SubBatchUnsupported(f"the forward batch uses {sorted(bad)}, which graph-mode loops do not handle "
                                      f"(multimodal input, speculative decoding, DP / two-batch overlap, ...)")
        return dataclasses.replace(fb, **{k: v for k, v in ch.items() if k in self._fields}), tok, bi

    def _plan(self, sfb, req_rows=None, write=None):
        """Plan (write ids) and attention metadata of `sfb`, or of the same batch reading/writing other request
        rows and slots (an extra pass).  Returns (metadata per backend, write loc, virtual loc, plan)."""
        r = self.runner
        fbv = sfb if req_rows is None else dataclasses.replace(sfb, req_pool_indices=req_rows, out_cache_loc=write)
        plan = r.runner_ids.own_plan(fbv)
        plan.bind(fbv, r.runner_ids)
        fbv.forward_metadata_ready = False
        if hasattr(r.model, "prepare_forward_batch"):
            r.model.prepare_forward_batch(fbv)
        r.attn_backend.init_forward_metadata(fbv)
        md = {id(be): be.forward_metadata for be in self.backends}
        return md, fbv.out_cache_loc, fbv.out_cache_loc_virtual, fbv.iteration_ids, fbv

    def _group(self, fb, logits, rows, keys):
        r = self.runner
        info = [rows[k] for k in keys]
        b_idx = [x[0] for x in info]
        spans = [(x[1], x[2]) for x in info]
        sfb, tok, bi = self._subbatch(fb, b_idx, spans)
        dev = sfb.input_ids.device
        R, T = len(keys), int(tok.shape[0])
        passes = max(len(self.slots.held[k]["rows"]) for k in keys) + 1
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
        from sglang.srt.runtime_context import get_forward
        ctx = _Ctx()
        ctx.backends = self.backends
        ctx.md, ctx.loc, ctx.virt, ctx.plan = {}, {}, {}, {}
        mctx = r.model_context() if hasattr(r, "model_context") else contextlib.nullcontext()
        with mctx, forward_context(ForwardContext(attn_backend=r.attn_backend), forward_batch=sfb):
            pos = sfb.positions.long()
            for p in range(1, passes):
                rr = torch.tensor([self.slots.rows(k, p) if p <= len(self.slots.held[k]["rows"]) else 0
                                   for k in keys], dtype=sfb.req_pool_indices.dtype).to(dev)
                req_of_tok = torch.repeat_interleave(torch.arange(R, device=dev),
                                                     torch.tensor([e - s for s, e in spans], device=dev))
                write = r.req_to_token_pool.req_to_token[rr.long()[req_of_tok], pos].to(sfb.out_cache_loc.dtype)
                md, loc, virt, plan, _ = self._plan(sfb, rr, write)
                ctx.md[p], ctx.loc[p], ctx.virt[p], ctx.plan[p] = md, loc, virt, plan
            md, loc, virt, plan, sfb = self._plan(sfb)
            ctx.md[0], ctx.loc[0], ctx.virt[0], ctx.plan[0] = md, loc, virt, plan
            ctx.fb, ctx.cur = sfb, 0
            sub_rows = []
            o = 0
            for j, k in enumerate(keys):
                _, s, e, ph, pfx = rows[k]
                sub_rows.append((k, j, o, o + (e - s), ph, pfx))
                o += e - s
            self.ly.ctx = ctx
            prep = getattr(r.model, "prepare_for_forward", None)
            if prep is not None:
                prep(sfb)
            # LoRA (--enable-lora): the adapter routing of the step covers the whole batch; the sub-batch gets its own
            lm = getattr(r, "lora_manager", None)
            if lm is not None:
                lm.prepare_lora_batch(sfb)
                self.counters["lora_rows"] = self.counters.get("lora_rows", 0) + sum(
                    1 for x in (sfb.lora_ids or []) if x is not None)
            nl = None
            gk = self._graph_key(keys, sfb) if T == R else None
            if gk is not None and self.graphs.get(gk, 0) is not None:
                try:
                    nl = self._graph_step(gk, sfb, ctx, sub_rows, R)
                finally:
                    self.ly.restore_all()
                    self.ly.ctx = None
                    ctx.use(0)
            if nl is None:
                self.ly.ctx = ctx
                try:
                    nl = self._eager(sfb, sub_rows, T, R)
                finally:
                    self.ly.restore_all()
                    self.ly.ctx = None
        if nl is None or nl.shape[0] != R:
            raise RuntimeError(f"livectl: the sub-batch forward returned {None if nl is None else tuple(nl.shape)} "
                               f"next-token logits for {R} requests")
        nl = nl[:R]
        logits[bi] = nl.to(logits.dtype)
        logit_ops = self.sub._logit_ops
        self.sub._logit_ops = None
        self.counters["subpasses"] += 1
        self.counters["rows"] += R
        self.counters["tokens"] += T
        return (b_idx, logit_ops)

    def _eager(self, sfb, sub_rows, T, R, finish=True, begin=True):
        """The sub-batch forward pass through the model's own forward with the eager controller."""
        from sglang.srt.runtime_context import get_forward
        try:
            if begin:
                self.sub.begin_pass(sub_rows, T, T, R)
            with get_forward().scoped(forward_batch=sfb):
                res = self.runner.model.forward(sfb.input_ids, sfb.positions, sfb)
            if finish:
                self.sub.end_pass()
            else:
                self.sub.abort_pass()
        except BaseException:
            self.sub.abort_pass()
            raise
        return getattr(res, "next_token_logits", None)

    # ------------------------------------------------------------ recorded decode steps ----

    def _lean_key(self, sfb):
        """The attention backend picks its decode kernel on the host from the batch's lengths (Lean vs split-KV);
        a recording holds one choice, so the choice is part of the graph key."""
        be = self.runner.attn_backend
        gate = getattr(be, "_lean_decode_seqlen_gate", None)
        if gate is None or getattr(be, "enable_lean_attention", None) is not None:
            return None
        if self._attn_kinds is None:
            kinds = set()
            for m in self.runner.model.modules():
                if hasattr(m, "tp_q_head_num") and hasattr(m, "tp_k_head_num") and hasattr(m, "layer_id"):
                    kinds.add((int(m.tp_q_head_num), int(m.tp_q_head_num // max(1, m.tp_k_head_num)),
                               bool(getattr(m, "qk_head_dim", 0) != getattr(m, "v_head_dim", 0))))
            self._attn_kinds = sorted(kinds)
        return tuple(bool(gate(h, g, sfb.batch_size, sfb.seq_lens_sum, mla)) for h, g, mla in self._attn_kinds)

    def _graph_key(self, keys, sfb):
        """A decode step of a sub-batch can be replayed from a CUDA graph when what it computes depends only on
        the token values, positions, cache slots and lengths: every row decodes one token, the schedule is a fixed
        loop and no row needs a per-site operation of the eager controller.  Other cases run eagerly."""
        if not self.use_graphs or len(keys) > self.max_graph_rows or not sfb.forward_mode.is_decode():
            return None
        sched = None
        for k in keys:
            rs = self.sub.req.get(k)
            if rs is None or rs.adaptive_pending or not rs.loops or any(rl.dynamic for rl in rs.loops):
                return None
            p = rs.prof
            if p is None or p.n_mon or p.n_vec or p.rules or rs.capture is not None or rs.score or rs.force:
                return None
            sk = tuple((rl.plan.key, rl.repeats) for rl in rs.loops)
            if sched is None:
                sched = sk
            elif sk != sched:
                return None
        return (sched, len(keys), self._lean_key(sfb))

    def _graph_step(self, gk, sfb, ctx, sub_rows, R):
        """Replay (recording first when the schedule is seen the second time) the decode step.  Returns the
        next-token logits, or None when this step runs eagerly."""
        st = self.graphs.get(gk)
        plans = [self.sub.loop.plans.get(pk) for pk, _ in gk[0]]
        if st is not None and any(pl is None or id(pl) != i for pl, i in zip(plans, st["plan_ids"])):
            self.graphs.pop(gk, None)
            st = None
        if st is None:
            n = self.seen.get(gk, 0)
            self.seen[gk] = n + 1
            if n < 1:
                return None
            return self._capture(gk, sfb, ctx, sub_rows, R, plans)
        t = time.perf_counter()
        b = st["buf"]
        ok = all(_refill(b["md"][p], ctx.md[p]) and _refill(b["loc"][p], ctx.loc[p]) for p in ctx.md)
        if ok:
            ok = _refill(b["ids"], sfb.input_ids) and _refill(b["pos"], sfb.positions) and \
                _refill(b["seq"], sfb.seq_lens)
        if not ok:
            self.counters["graph_misfit"] += 1
            return None
        self.sub.begin_pass(sub_rows, R, R, R)
        st["graph"].replay()
        lp = self.sub.loop.lp
        if lp is not None:
            lp.next_base, lp.order_ok = self.sub.loop.n, True
        bt = self.sub.batch
        if bt is not None:
            bt.hit = set(range(len(self.sub.sites)))
        self.sub.end_pass()
        self.counters["graph_replays"] += 1
        self.ms_graph = getattr(self, "ms_graph", 0.0) + 1000.0 * (time.perf_counter() - t)
        return b["out"]

    def _capture(self, gk, sfb, ctx, sub_rows, R, plans):
        r = self.runner
        cap = R * int(getattr(r.model_config, "context_len", 0) or getattr(r.req_to_token_pool, "row_width", 0))
        b = {"md": {p: {k: _static(v, cap) for k, v in ctx.md[p].items()} for p in ctx.md},
             "loc": {p: ctx.loc[p].clone() for p in ctx.loc},
             "ids": sfb.input_ids.clone(), "pos": sfb.positions.clone(), "seq": sfb.seq_lens.clone()}
        sfb_s = dataclasses.replace(sfb, input_ids=b["ids"], positions=b["pos"], seq_lens=b["seq"],
                                    out_cache_loc=b["loc"][0])
        cs = _Ctx()
        cs.backends, cs.md, cs.loc, cs.virt, cs.plan = ctx.backends, b["md"], b["loc"], ctx.virt, ctx.plan
        cs.fb, cs.cur = sfb_s, None
        cs.use(0)
        self.ly.ctx = cs
        t = time.perf_counter()
        # this step's result with the persistent buffers (also warms up the kernels for that metadata)
        out_now = self._eager(sfb_s, sub_rows, R, R)
        out_now = out_now.clone() if out_now is not None else None
        if self.gpool is None:
            self.gpool = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph()
        try:
            torch.cuda.synchronize()
            self.sub.begin_pass(sub_rows, R, R, R)      # host-side preparation outside the recording
            try:
                cs.use(0)
                with torch.cuda.graph(g, pool=self.gpool):
                    b["out"] = self._eager(sfb_s, sub_rows, R, R, finish=False, begin=False)
            finally:
                self.sub.abort_pass()
        except Exception as e:
            self.counters["graph_capture_failed"] += 1
            log.warning("livectl: could not record the sub-batch step (%s: %s); it keeps running eagerly",
                        type(e).__name__, e)
            self.use_graphs = False
            return out_now
        self.graphs[gk] = {"graph": g, "buf": b, "plan_ids": [id(pl) for pl in plans]}
        self.counters["graph_captures"] += 1
        self.ms_capture = getattr(self, "ms_capture", 0.0) + 1000.0 * (time.perf_counter() - t)
        return out_now

    def status(self):
        return {"counters": dict(self.counters), "host_ms_total": round(self.ms, 1),
                "host_ms_graph_replay": round(getattr(self, "ms_graph", 0.0), 1),
                "host_ms_graph_capture": round(getattr(self, "ms_capture", 0.0), 1), "graphs": len(self.graphs),
                "visit_tokens_held": self.slots.tokens, "visit_tokens_peak": self.slots.peak_tokens,
                "requests_holding": len(self.slots.held)}
