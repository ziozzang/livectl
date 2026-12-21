# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""Which SGLang versions this adapter was tested with, and every SGLang internal it touches."""
from livectl_core.compat import Sym

# [lowest tested, first untested).  Outside it the plugin refuses to load unless LIVECTL_ALLOW_UNTESTED=1.
TESTED = ("1.0.0", "1.1.0")

S = "sglang.srt.managers.scheduler:Scheduler"
M = "sglang.srt.model_executor.model_runner:ModelRunner"
SYMBOLS = [
    Sym("sglang.srt.plugins.hook_registry:HookRegistry.register", why="the official way to wrap a method"),
    Sym("sglang.srt.plugins.hook_registry:HookType", attrs=("BEFORE", "AFTER", "AROUND")),
    Sym(S + ".handle_generate_request", ("recv_req",), "read custom_params; force the cache namespace (extra_key)"),
    Sym(S + ".process_batch_result", ("batch", "result"), "turn failures / stops into request results"),
    Sym(S + ".handle_rpc_request", ("recv_req",), "control calls (RpcReqInput method='livectl')"),
    Sym(M + ".forward", ("forward_batch",), "map token rows to requests around the forward pass"),
    Sym(M + ".init_cuda_graphs", why="graph mode: install the recorded operations before capture"),
    Sym(M + ".sample", ("logits_output", "forward_batch"), "score / force logits before sampling"),
    Sym("sglang.srt.managers.io_struct:RpcReqInput"),
    Sym("sglang.srt.managers.io_struct:RpcReqOutput"),
    Sym("sglang.srt.managers.req_types:FINISH_ABORT"),
    Sym("sglang.srt.managers.req_types:FINISH_MATCHED_STR"),
    Sym("sglang.srt.layers.layer_boundary.residual.batch:snapshot", ("hidden_states", "forward_batch"),
        "read the complete residual stream between layers"),
    Sym("sglang.srt.layers.layer_boundary.residual.batch:set_written", ("hidden_states", "forward_batch"),
        "hand a tensor to the next layer as the written residual stream (layer loops)"),
    # graph-mode layer loops (subrun.py)
    Sym(M + ".model_context", why="graph-mode loops: run the sub-batch in the runner's model scope"),
    Sym("sglang.srt.model_executor.forward_context:ForwardContext", why="graph-mode loops: context of the sub-batch"),
    Sym("sglang.srt.model_executor.forward_context:forward_context", ("ctx", "forward_batch")),
    Sym("sglang.srt.runtime_context:get_forward", why="graph-mode loops: per-forward flags of the sub-batch"),
    Sym("sglang.srt.model_executor.forward_batch_info:ForwardBatch",
        why="graph-mode loops: the sub-batch is a ForwardBatch cut to the looping requests"),
    Sym("sglang.srt.mem_cache.memory_pool:ReqToTokenPool.alloc_rows", ("need_size",),
        "graph-mode loops: one request-table row per extra pass of a looping request"),
    Sym("sglang.srt.mem_cache.memory_pool:ReqToTokenPool.free_rows", ("indices",)),
    Sym("sglang.srt.mem_cache.memory_pool:ReqToTokenPool.write", ("indices", "values")),
    Sym("sglang.srt.mem_cache.allocator.base:BaseTokenToKVPoolAllocator.alloc", ("need_size",),
        "graph-mode loops: KV slots of the extra passes, from SGLang's own pool"),
    Sym("sglang.srt.mem_cache.allocator.base:BaseTokenToKVPoolAllocator.free", ("free_index",)),
    Sym("sglang.srt.mem_cache.kv.alloc.runner_ids:RunnerIds.own_plan", ("forward_batch",),
        "graph-mode loops: write ids of the sub-batch and of each extra pass"),
    Sym("sglang.srt.mem_cache.kv.alloc.iteration_ids:IterationIds.bind", ("batch", "reader")),
]

# Decoder-layer call contract: parameter names the loop replay passes by keyword.
LAYER_PARAMS = ("positions", "hidden_states", "forward_batch")
