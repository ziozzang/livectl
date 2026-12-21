# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
livectl_vllm.subrun -- layer loops (and other eager-only features) while vLLM runs its compiled / CUDA-graph
forward pass.

A recorded forward pass runs every layer once, in order, for every token row.  A layer loop changes which layer
runs next, so it cannot be part of the recording.  Instead:

1. vLLM runs its own recorded forward pass for the whole batch, untouched.  Requests without such a feature are
   computed exactly as without livectl -- nothing is added to their computation or to their KV cache.
2. Right after it, before sampling, the requests that need a loop ("sub-batch requests") are computed once more
   on their own: a separate, smaller eager forward pass over only their token rows, with livectl's eager
   controller (the same code as in eager mode, so layer loops, adaptive loops, per-token loops, probes and
   steering behave as there).  Its final hidden states replace those rows before the logits are computed.
3. The keys/values that the extra visits of a loop write go to a separate paged pool owned by livectl
   (`LoopPool`).  Only sub-batch requests get blocks in it, as many as their length needs.  vLLM's own KV pool
   is not touched, so the number of requests vLLM can hold is unchanged.

The base pass also computes the sub-batch rows (they are part of the batch vLLM scheduled); that work is
discarded.  Its writes to the sub-batch requests' own KV slots are overwritten by step 2, which writes every
layer's KV for those rows again.

Requests with different loop schedules are run as separate sub-batches, so no request computes a layer visit
it does not need.

vLLM internals used here (checked in compat.py): `build_attn_metadata` (attention metadata for the sub-batch),
`set_forward_context(..., skip_compiled=True)` (run the model's own forward eagerly), the runner's block tables
and slot mappings of the step (saved by a wrapper of `prepare_attn`), and `Attention.kv_cache`.
"""
import dataclasses
import logging
import math
import os
import time

import numpy as np
import torch

from livectl_core.loops import LoopError

from .layers import VllmLayers

log = logging.getLogger("livectl")


def _alloc_like(t, dim, n):
    """A new zero tensor shaped like `t` except size `n` in dimension `dim`, with the same dimension order in
    memory (vLLM's per-layer KV views are permuted views of a larger allocation)."""
    perm = sorted(range(t.dim()), key=lambda d: (-t.stride(d), d))
    shape = list(t.shape)
    shape[dim] = n
    phys = torch.zeros([shape[d] for d in perm], dtype=t.dtype, device=t.device)
    inv = [0] * len(perm)
    for i, d in enumerate(perm):
        inv[d] = i
    return phys.permute(inv)


class LoopPool:
    """Blocks for the per-visit KV of looping requests, per KV-cache group.  Block ids index every visit tensor
    of that group (each visit has its own tensor), so a request needs one id list per group."""

    def __init__(self, block_sizes, tokens):
        self.bs = list(block_sizes)
        self.nb = [max(2, math.ceil(tokens / b)) for b in self.bs]
        self.free = [list(range(n - 1, -1, -1)) for n in self.nb]
        self.held = {}             # request key -> [[block id] per group]
        self.peak = [0] * len(self.bs)

    def ensure(self, key, ntok):
        """Make sure `key` owns enough blocks in every group for `ntok` tokens.  False when the pool is full."""
        h = self.held.get(key)
        if h is None:
            h = self.held[key] = [[] for _ in self.bs]
        for g, b in enumerate(self.bs):
            need = math.ceil(ntok / b) - len(h[g])
            if need > len(self.free[g]):
                return False
            for _ in range(max(need, 0)):
                h[g].append(self.free[g].pop())
            self.peak[g] = max(self.peak[g], self.nb[g] - len(self.free[g]))
        return True

    def release(self, key):
        h = self.held.pop(key, None)
        if h:
            for g, ids in enumerate(h):
                self.free[g].extend(reversed(ids))

    def used_blocks(self):
        return [n - len(f) for n, f in zip(self.nb, self.free)]


class PoolVisit:
    """The KV tensor of one extra visit (layer, pass) of a loop, in the pool's block numbering."""
    __slots__ = ("layer", "t", "nbytes")

    def __init__(self, layer, t):
        self.layer, self.t = layer, t
        self.nbytes = t.numel() * t.element_size()


class PoolLayers(VllmLayers):
    """Layer adapter of the eager sub-batch.  Differences to the eager-mode adapter: per-visit caches are
    pool tensors (sized by the pool, not by vLLM's whole KV cache) and binding one also switches that layer's
    attention metadata and slot mapping to the pool's block table for the duration of the call."""

    def __init__(self, model, runner, tokens):
        super().__init__(model)
        self.runner = runner
        self.names = [a.layer_name for a in self.attn]
        cfg = runner.kv_cache_config
        self.groups = cfg.kv_cache_groups
        where = {}
        for g, grp in enumerate(self.groups):
            for n in grp.layer_names:
                where[n] = g
        self.group_of = []
        for i, n in enumerate(self.names):
            g = where.get(n, where.get(self.names[self._owner[i]]))
            if g is None:
                raise RuntimeError(f"livectl: attention layer {n} is in no KV-cache group")
            self.group_of.append(g)
        # kernel block size per group (vLLM may address the attention kernel in smaller blocks)
        kbs = {}
        for grp_list in runner.attn_groups:
            for ag in grp_list:
                kbs[ag.kv_cache_group_id] = ag.kernel_block_size
        self.block_size = [int(grp.block_size) for grp in self.groups]
        self.kernel_bs = [int(kbs.get(g) or self.block_size[g]) for g in range(len(self.groups))]
        self.pool = LoopPool(self.block_size, tokens)
        self.ctx = None            # set by SubRunner for the duration of one sub-batch forward
        self._saved = {}

    def _geometry(self, L):
        """(dimension of blocks, kernel blocks per pool block) of layer L's KV view."""
        kv = self.attn[L].kv_cache
        g = self.group_of[L]
        # logical per-layer view [blocks, heads, tokens in a block, 2 * head size] (vLLM 0.35); check it
        if kv.dim() != 4 or kv.shape[2] != self.kernel_bs[g] or self.block_size[g] % self.kernel_bs[g]:
            raise RuntimeError(f"livectl: unexpected KV view of layer {L}: shape {tuple(kv.shape)}, block size "
                               f"{self.block_size[g]}, kernel block size {self.kernel_bs[g]}")
        return 0, self.block_size[g] // self.kernel_bs[g]

    def cache_bytes(self, L):
        if not self._checked:
            self._check()
        kv = self.attn[L].kv_cache
        d, k = self._geometry(L)
        per_block = kv.numel() // kv.shape[d] * kv.element_size()
        return per_block * k * self.pool.nb[self.group_of[L]]

    def alloc(self, L):
        if not self._checked:
            self._check()
        kv = self.attn[L].kv_cache
        d, k = self._geometry(L)
        return PoolVisit(L, _alloc_like(kv, d, k * self.pool.nb[self.group_of[L]]))

    def bind(self, L, handle):
        a = self.attn[L]
        name = self.names[L]
        ctx = self.ctx
        if handle is None:
            s = self._saved.pop(L, None)
            if s is not None:
                a.kv_cache = s[0]
                if ctx is not None:
                    ctx.fc.attn_metadata[name] = s[1]
                    if s[2] is not None:
                        ctx.fc.slot_mapping[name] = s[2]
            return
        if ctx is None:
            raise RuntimeError("livectl: a per-visit cache was bound outside a sub-batch forward pass")
        if L not in self._saved:
            self._saved[L] = (a.kv_cache, ctx.fc.attn_metadata[name], ctx.fc.slot_mapping.get(name))
        g = self.group_of[L]
        a.kv_cache = handle.t
        ctx.fc.attn_metadata[name] = ctx.visit_md[g]
        if name in ctx.fc.slot_mapping:
            ctx.fc.slot_mapping[name] = ctx.visit_slots[g]

    def restore_all(self):
        for L in list(self._saved):
            self.bind(L, None)


class _Ctx:
    __slots__ = ("fc", "visit_md", "visit_slots")


class SubRunner:
    """Runs the sub-batch requests of one step through the eager controller `sub` (a livectl Core)."""

    def __init__(self, runner, sub, layers):
        self.runner, self.sub, self.ly = runner, sub, layers
        self.counters = {"steps": 0, "subpasses": 0, "rows": 0, "tokens": 0, "pool_full": 0, "graph_replays": 0,
                         "graph_captures": 0, "graph_capture_failed": 0}
        self.ms = 0.0
        self.ms_parts = {"sync": 0.0, "forward": 0.0, "graph_replay": 0.0, "graph_capture": 0.0}
        self.graphs = {}           # recorded sub-batch decode steps, see _graph_key
        self.seen = {}
        self.gpool = None
        self.max_graph_rows = int(os.environ.get("LIVECTL_SUB_GRAPH_ROWS", "8"))
        self.use_graphs = os.environ.get("LIVECTL_SUB_GRAPH", "1") != "0"
        # Tensor parallelism: the sub-batch's layers all-reduce across ranks.  Recording that into a CUDA graph of
        # our own would need vLLM's graph-capture context for its custom all-reduce buffers; untested, so with
        # more than one rank the sub-batch runs eagerly (every rank runs the same sub-batches in the same order,
        # because every rank holds the same request table and sees the same replicated residual stream).
        pc = getattr(runner.vllm_config, "parallel_config", None)
        self.tp = int(getattr(pc, "tensor_parallel_size", 1) or 1)
        if self.tp > 1 and os.environ.get("LIVECTL_SUB_GRAPH_TP") != "1":
            self.use_graphs = False
        # vLLM picks plain PyTorch implementations of its norm / rotary / activation operations when it compiles
        # the model (the compiler fuses them).  The sub-batch is not compiled: it uses the priority vLLM uses for
        # an uncompiled model on this platform (its CUDA kernels), as an eager-mode server does.
        self.prio = None
        if os.environ.get("LIVECTL_SUB_OPS", "eager") == "eager":
            import copy
            from vllm.config.compilation import CompilationMode
            from vllm.config.kernel import IrOpPriorityConfig
            from vllm.platforms import current_platform
            try:
                vc = copy.copy(runner.vllm_config)
                cc = copy.copy(vc.compilation_config)
                cc.mode = CompilationMode.NONE
                vc.compilation_config = cc
                self.prio = current_platform.get_default_ir_op_priority(vc)
            except Exception as e:       # same values as vLLM 0.35 on CUDA without compilation
                log.warning("livectl: eager op priority from the platform failed (%s); using vllm_c, native", e)
                self.prio = IrOpPriorityConfig.with_default(["vllm_c", "native"],
                                                            gelu_and_mul_sparse=["triton", "native"])
        self.saved_attn = None     # (block tables, slot mappings) of the current step, from prepare_attn
        self._checked = False

    # ------------------------------------------------------------------ per step ----

    def describe(self):
        ly = self.ly
        return {"block_size": ly.block_size, "kernel_block_size": ly.kernel_bs, "pool_blocks": ly.pool.nb,
                "group_of_layer": ly.group_of,
                "group_layers": [[ly.names.index(n) if n in ly.names else n for n in g.layer_names] for g in ly.groups]}

    def release(self, key):
        self.ly.pool.release(key)

    def run(self, ib, hidden_states, rows, groups):
        """rows: {request key: (index in batch, first token row, end, phase, tokens computed before)};
        groups: [[request key]] -- one sub-batch per schedule.  Writes the sub-batch rows of `hidden_states`.
        Returns ([(batch indices, the eager controller's logit operations)], [(request key, error)])."""
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import set_forward_context
        from vllm.v1.worker.gpu.attn_utils import build_attn_metadata

        if self.saved_attn is None:
            raise RuntimeError("livectl: the step's block tables were not seen (prepare_attn not wrapped?)")
        if not self._checked:
            from .compat import SUB_BATCH_FIELDS
            miss = [f for f in SUB_BATCH_FIELDS if not hasattr(ib, f)]
            if miss:
                raise RuntimeError(f"livectl: vLLM input batch lacks {miss}; graph-mode loops do not support this "
                                   f"vLLM version (see compat.md)")
            self._checked = True
        t0 = time.perf_counter()
        r = self.runner
        bts, sms = self.saved_attn
        dev = hidden_states.device
        # The recorded pass may read metadata buffers that vLLM staged without waiting; building the sub-batch
        # metadata reuses some of them, so let the device catch up first (only in steps with a sub-batch).
        torch.cuda.current_stream().synchronize()
        t1 = time.perf_counter()
        self.ms_parts["sync"] += 1000.0 * (t1 - t0)
        out, failed = [], []
        # pool blocks for the extra visits: cover the whole sequence after this step
        ok_groups = []
        for keys in groups:
            keep = []
            for k in keys:
                b = rows[k][0]
                n = int(ib.num_computed_tokens_np[b] + ib.num_scheduled_tokens[b])
                if self.ly.pool.ensure(k, n):
                    keep.append(k)
                else:
                    self.counters["pool_full"] += 1
                    failed.append((k, str(PoolFull(k))))
            if keep:
                ok_groups.append(keep)
        try:
            for keys in ok_groups:
                out.append(self._group(ib, hidden_states, rows, keys, bts, sms, dev))
        finally:
            if ok_groups:
                self._lora_restore(ib)
        self.counters["steps"] += 1
        self.ms += 1000.0 * (time.perf_counter() - t0)
        return out, failed

    # ------------------------------------------------------------------ one sub-batch ----

    def _tables(self, keys, R, positions, req_of_tok, dev):
        """Pool block tables (kernel numbering) and slots of the extra visits, per KV-cache group."""
        vis_bt, vis_sm = [], []
        for g, bs in enumerate(self.ly.block_size):
            ids = [self.ly.pool.held[k][g] for k in keys]
            w = max(len(x) for x in ids)
            tab = np.zeros((R, w), dtype=np.int32)
            for i, x in enumerate(ids):
                tab[i, :len(x)] = x
            tab_t = torch.from_numpy(tab).to(dev, non_blocking=True)
            kb = self.ly.block_size[g] // self.ly.kernel_bs[g]
            if kb > 1:          # the kernel addresses smaller blocks: pool block b = kernel blocks b*kb .. b*kb+kb-1
                ktab = (tab_t.long()[:, :, None] * kb + torch.arange(kb, device=dev)).reshape(R, -1).int()
            else:
                ktab = tab_t
            vis_bt.append(ktab)
            vis_sm.append(tab_t.long()[req_of_tok, positions.long() // bs] * bs + positions.long() % bs)
        return vis_bt, vis_sm

    def _metadata(self, common, main_bt, main_sm, vis_bt, vis_sm):
        from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
        main_md = build_attn_metadata(block_tables=main_bt, slot_mappings=main_sm, **common)
        visit_md = []
        for g in range(len(self.ly.groups)):
            names = [n for n in self.ly.groups[g].layer_names if n in main_md]
            m = main_md[names[0]] if names else None
            if m is None:
                visit_md.append(None)
                continue
            if not (dataclasses.is_dataclass(m) and hasattr(m, "block_table") and hasattr(m, "slot_mapping")):
                raise RuntimeError(f"livectl: attention metadata {type(m).__name__} has no block_table / "
                                   f"slot_mapping fields; graph-mode loops support this backend only")
            visit_md.append(dataclasses.replace(m, block_table=vis_bt[g], slot_mapping=vis_sm[g]))
        slot_by_layer = {}
        for g, grp in enumerate(self.ly.groups):
            for n in grp.layer_names:
                slot_by_layer[n] = main_sm[g]
        ctx = _Ctx()
        ctx.visit_md, ctx.visit_slots = visit_md, vis_sm
        return main_md, slot_by_layer, ctx

    def _forward(self, main_md, slot_by_layer, ctx, T, ids, positions, sub_rows, R, finish=True, begin=True):
        """The sub-batch forward pass through the model's own uncompiled forward with the eager controller."""
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context, set_forward_context
        r = self.runner
        import contextlib
        prio = self.prio.set_priority() if self.prio is not None else contextlib.nullcontext()
        with prio, set_forward_context(main_md, r.vllm_config, num_tokens=T,
                                       cudagraph_runtime_mode=CUDAGraphMode.NONE, slot_mapping=slot_by_layer,
                                       skip_compiled=True):
            ctx.fc = get_forward_context()
            self.ly.ctx = ctx
            try:
                if begin:
                    self.sub.begin_pass(sub_rows, T, T, R)
                emb = r.model.embed_input_ids(ids)
                h = r.model(input_ids=ids, positions=positions, intermediate_tensors=None, inputs_embeds=emb)
                if isinstance(h, tuple):
                    h = h[0]
                if finish:
                    self.sub.end_pass()
                else:
                    self.sub.abort_pass()
            except BaseException:
                self.sub.abort_pass()
                raise
            finally:
                self.ly.restore_all()
                self.ly.ctx = None
        return h

    def _lora_set(self, ib, b_idx, lens):
        """LoRA (--enable-lora): vLLM maps the step's token rows to adapters for the whole batch; the sub-batch
        has other rows, so it gets a mapping of its own for its forward pass (restored by _lora_restore before the
        batch's logits are computed).  Returns True when a sub-batch row uses an adapter."""
        r = self.runner
        if not getattr(r, "lora_config", None):
            return False
        st = r.lora_state
        lid = st.lora_ids[ib.idx_mapping_np[b_idx]]
        r._set_active_loras(tuple(int(x) for x in lid), tuple(int(x) for x in lid.repeat(lens)),
                            st.get_activate_loras([ib.req_ids[int(b)] for b in b_idx]))
        self.counters["lora_rows"] = self.counters.get("lora_rows", 0) + int((lid != 0).sum())
        return bool((lid != 0).any())

    def _lora_restore(self, ib):
        r = self.runner
        if not getattr(r, "lora_config", None):
            return
        r._set_active_loras(*r.lora_state.make_lora_inputs(ib.req_ids, ib.idx_mapping_np, ib.num_scheduled_tokens,
                                                            np.diff(ib.cu_num_logits_np)))

    def _graph_key(self, keys, lens):
        """A sub-batch can be recorded into a CUDA graph when what it computes depends only on the token values
        and the cache positions: every row decodes one token, the schedule is a fixed loop, and no row needs a
        per-site operation of the eager controller (monitors, vectors, rules, captures, forced tokens).  Those
        cases run eagerly every step."""
        if not self.use_graphs or len(keys) > self.max_graph_rows or int(lens.max()) != 1:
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
        return (sched, len(keys))

    def _graph_run(self, gk, keys, sub_rows, ids, positions, seq_lens, main_bt, main_sm, vis_bt, vis_sm, common):
        """Replay (recording first if needed) the decode step of a fixed-loop sub-batch.  Returns the hidden
        states, or None when this step must run eagerly (first sight of the schedule = warm-up)."""
        st = self.graphs.get(gk)
        plans = [self.sub.loop.plans.get(pk) for pk, _ in gk[0]]
        if st is not None and any(pl is None or id(pl) != i for pl, i in zip(plans, st["plan_ids"])):
            self.graphs.pop(gk, None)          # a plan was freed and allocated again: its caches moved
            st = None
        if st is None:
            n = self.seen.get(gk, 0)
            self.seen[gk] = n + 1
            if n < 1:
                return None
            return self._capture(gk, keys, sub_rows, ids, positions, seq_lens, main_bt, main_sm, vis_bt, vis_sm,
                                 common, plans)
        t = time.perf_counter()
        b = st["buf"]
        b["ids"].copy_(ids)
        b["pos"].copy_(positions)
        b["seq"].copy_(seq_lens)
        for g in range(len(main_bt)):
            b["bt"][g].zero_()
            b["bt"][g][:, :main_bt[g].shape[1]].copy_(main_bt[g])
            b["sm"][g].copy_(main_sm[g])
            b["vbt"][g].zero_()
            b["vbt"][g][:, :vis_bt[g].shape[1]].copy_(vis_bt[g])
            b["vsm"][g].copy_(vis_sm[g])
        # host-side bookkeeping of the eager controller (steps, traces, stop requests); nothing runs on the device
        self.sub.begin_pass(sub_rows, len(keys), len(keys), len(keys))
        st["graph"].replay()
        lp = self.sub.loop.lp
        if lp is not None:
            lp.next_base, lp.order_ok = self.sub.loop.n, True
        bt = self.sub.batch
        if bt is not None:
            bt.hit = set(range(len(self.sub.sites)))
        self.sub.end_pass()
        self.counters["graph_replays"] += 1
        self.ms_parts["graph_replay"] += 1000.0 * (time.perf_counter() - t)
        return b["out"]

    def _capture(self, gk, keys, sub_rows, ids, positions, seq_lens, main_bt, main_sm, vis_bt, vis_sm, common, plans):
        t = time.perf_counter()
        r = self.runner
        R = len(keys)
        dev = ids.device
        mml = int(r.max_model_len)
        b = {"ids": ids.clone(), "pos": positions.clone(), "seq": seq_lens.clone(),
             "qsl": torch.arange(R + 1, device=dev, dtype=torch.int32),
             "bt": [torch.zeros((R, x.shape[1] if x.dim() == 2 else 1), dtype=x.dtype, device=dev) for x in self.saved_attn[0]],
             "sm": [x.clone() for x in main_sm],
             "vbt": [torch.zeros((R, -(-mml // self.ly.kernel_bs[g])), dtype=vis_bt[g].dtype, device=dev)
                     for g in range(len(vis_bt))],
             "vsm": [x.clone() for x in vis_sm]}
        for g in range(len(main_bt)):
            b["bt"][g][:, :main_bt[g].shape[1]].copy_(main_bt[g])
            b["vbt"][g][:, :vis_bt[g].shape[1]].copy_(vis_bt[g])
        rq = torch.arange(R, device=dev)
        cm = dict(common, num_reqs=R, num_tokens=R, query_start_loc_gpu=b["qsl"],
                  query_start_loc_cpu=torch.arange(R + 1, dtype=torch.int32), max_query_len=1, seq_lens=b["seq"],
                  max_seq_len=mml, seq_lens_cpu_upper_bound=torch.full((R,), mml, dtype=torch.int32),
                  positions=b["pos"], is_prefilling=torch.zeros(R, dtype=torch.bool), rswa_prefix_lens=None)
        main_md, slot_by_layer, ctx = self._metadata(cm, b["bt"], b["sm"], b["vbt"], b["vsm"])
        for m in list(main_md.values()) + [x for x in ctx.visit_md if x is not None]:
            if getattr(m, "rswa_prefix_lens", None) is not None or getattr(m, "mm_prefix_range_tensor", None) is not None:
                self.graphs[gk] = None
                return None
        # this step's result, computed with the static buffers (also warms up the kernels for that metadata)
        h = self._forward(main_md, slot_by_layer, ctx, R, b["ids"], b["pos"], sub_rows, R)
        out_now = h.clone()
        if self.gpool is None:
            self.gpool = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph()
        try:
            torch.cuda.synchronize()
            # host-side preparation (makes small device tensors from host lists) must happen outside the recording
            self.sub.begin_pass(sub_rows, R, R, R)
            try:
                with torch.cuda.graph(g, pool=self.gpool):
                    hh = self._forward(main_md, slot_by_layer, ctx, R, b["ids"], b["pos"], sub_rows, R, finish=False,
                                       begin=False)
                    b["out"] = hh
            finally:
                self.sub.abort_pass()
        except Exception as e:
            self.counters["graph_capture_failed"] += 1
            log.warning("livectl: could not record the sub-batch step (%s: %s); it keeps running eagerly",
                        type(e).__name__, e)
            self.use_graphs = False
            return out_now
        self.graphs[gk] = {"graph": g, "buf": b, "plan_ids": [id(pl) for pl in plans], "md": (main_md, ctx)}
        self.counters["graph_captures"] += 1
        self.ms_parts["graph_capture"] += 1000.0 * (time.perf_counter() - t)
        return out_now

    def _group(self, ib, hidden_states, rows, keys, bts, sms, dev):
        info = [rows[k] for k in keys]
        b_idx = np.array([x[0] for x in info], dtype=np.int64)
        spans = [(x[1], x[2]) for x in info]
        lens = np.array([e - s for s, e in spans], dtype=np.int64)
        tok_np = np.concatenate([np.arange(s, e) for s, e in spans])
        R, T = len(keys), int(tok_np.shape[0])
        tok = torch.from_numpy(tok_np).to(dev, non_blocking=True)
        bi = torch.from_numpy(b_idx).to(dev, non_blocking=True)
        qsl_np = np.zeros(R + 1, dtype=np.int32)
        qsl_np[1:] = np.cumsum(lens)
        qsl_cpu = torch.from_numpy(qsl_np)
        seq_ub = ib.seq_lens_cpu_upper_bound[torch.from_numpy(b_idx)]
        seq_lens = ib.seq_lens[bi]
        positions = ib.positions[tok]
        req_of_tok = torch.repeat_interleave(torch.arange(R, device=dev), torch.from_numpy(lens).to(dev))
        main_bt = [bt[bi] for bt in bts]
        main_sm = [sm[tok] for sm in sms]
        vis_bt, vis_sm = self._tables(keys, R, positions, req_of_tok, dev)
        common = dict(attn_groups=self.runner.attn_groups, num_reqs=R, num_tokens=T,
                      query_start_loc_gpu=qsl_cpu.to(dev, non_blocking=True), query_start_loc_cpu=qsl_cpu,
                      max_query_len=int(lens.max()), seq_lens=seq_lens, max_seq_len=int(seq_ub.max().item()),
                      kv_cache_config=self.runner.kv_cache_config, seq_lens_cpu_upper_bound=seq_ub,
                      positions=positions, is_prefilling=torch.from_numpy(ib.is_prefilling_np[b_idx]),
                      rswa_prefix_lens=None if ib.prompt_lens is None else ib.prompt_lens[bi],
                      req_idx=ib.idx_mapping_np[b_idx])
        sub_rows = []
        for j, k in enumerate(keys):
            _, s, e, ph, pfx = rows[k]
            sub_rows.append((k, j, int(qsl_np[j]), int(qsl_np[j + 1]), ph, pfx))
        ids = ib.input_ids[tok]
        t2 = time.perf_counter()
        h = None
        has_lora = self._lora_set(ib, b_idx, lens)
        gk = None if has_lora else self._graph_key(keys, lens)
        if gk is not None and self.graphs.get(gk, 0) is not None:
            h = self._graph_run(gk, keys, sub_rows, ids, positions, seq_lens, main_bt, main_sm, vis_bt, vis_sm,
                                common)
        if h is None:
            main_md, slot_by_layer, ctx = self._metadata(common, main_bt, main_sm, vis_bt, vis_sm)
            h = self._forward(main_md, slot_by_layer, ctx, T, ids, positions, sub_rows, R)
            self.ms_parts["forward"] += 1000.0 * (time.perf_counter() - t2)
        hidden_states[tok] = h.to(hidden_states.dtype)
        logit_ops = self.sub._logit_ops
        self.sub._logit_ops = None
        self.counters["subpasses"] += 1
        self.counters["rows"] += R
        self.counters["tokens"] += T
        return (b_idx, logit_ops)

    def status(self):
        ly = self.ly
        prio = None
        if self.prio is not None:
            prio = dataclasses.asdict(self.prio) if dataclasses.is_dataclass(self.prio) else str(self.prio)
        per_layer = {}
        return {"counters": dict(self.counters), "host_ms_total": round(self.ms, 1),
                "host_ms_parts": {k: round(v, 1) for k, v in self.ms_parts.items()}, "graphs": len(self.graphs), "op_priority": prio,
                "pool": {"block_size": ly.block_size, "blocks": ly.pool.nb, "used_blocks": ly.pool.used_blocks(),
                         "peak_blocks": ly.pool.peak, "requests_holding": len(ly.pool.held)},
                "per_layer": per_layer}


class PoolFull(LoopError):
    def __init__(self, key):
        super().__init__(f"livectl: the loop KV pool is full (request {key}); start the server with a larger "
                         f"LIVECTL_LOOP_POOL_TOKENS")
        self.key = key


def pool_tokens():
    try:
        v = int(os.environ.get("LIVECTL_LOOP_POOL_TOKENS", "65536"))
    except ValueError:
        raise ValueError("livectl: LIVECTL_LOOP_POOL_TOKENS must be an integer")
    if v < 256:
        raise ValueError("livectl: LIVECTL_LOOP_POOL_TOKENS must be at least 256")
    return v
