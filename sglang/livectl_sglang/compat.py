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
]

# Decoder-layer call contract: parameter names the loop replay passes by keyword.
LAYER_PARAMS = ("positions", "hidden_states", "forward_batch")
