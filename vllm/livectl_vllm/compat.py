# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""Which vLLM versions this adapter was tested with, and every vLLM internal it touches."""
from livectl_core.compat import Sym

# [lowest tested, first untested).  Outside it the plugin refuses to load unless LIVECTL_ALLOW_UNTESTED=1.
TESTED = ("0.34.0", "0.36.0")

R = "vllm.v1.worker.gpu.model_runner:GPUModelRunner"
SYMBOLS = [
    Sym(R + ".load_model", why="install hooks once the model exists"),
    Sym(R + ".add_requests", ("scheduler_output",), "read vllm_xargs of new requests"),
    Sym(R + ".prepare_inputs", why="map token rows to requests for the coming forward pass"),
    Sym(R + ".sample", ("hidden_states", "input_batch", "grammar_output"), "close the pass before sampling"),
    Sym(R + "._remove_request", ("req_id",), "drop per-request state"),
    Sym(R + "._dummy_run", ("num_tokens", "uniform_decode"), "start-up self-test forward pass"),
    Sym("vllm.compilation.caching:aot_compile_hash_factors", ("vllm_config",),
        "graph mode: mark the compile-cache key"),
    Sym("vllm.v1.worker.gpu_worker:Worker.compile_or_warm_up_model", why="run the self-test after warm-up"),
    Sym("vllm.v1.engine.core:EngineCore.preprocess_add_request", ("request",), "force the cache namespace"),
    Sym("vllm.v1.engine.core:EngineCore.collective_rpc", ("method", "timeout", "args", "kwargs"),
        "reach every worker; mirror profile digests"),
    Sym("vllm.v1.core.sched.scheduler:Scheduler.update_from_output", ("scheduler_output", "model_runner_output"),
        "turn worker-side failures / stops into request results"),
    Sym("vllm.v1.core.sched.scheduler:Scheduler.finish_requests", why="end a stopped or failed request"),
    Sym("vllm.outputs:RequestError", ("code", "message")),
    Sym("vllm.v1.engine:EngineCoreOutput"),
    Sym("vllm.v1.engine:EngineCoreOutputs"),
    Sym("vllm.v1.engine:FinishReason", attrs=("STOP", "ERROR")),
    Sym("vllm.v1.request:RequestStatus", attrs=("FINISHED_STOPPED", "FINISHED_ERROR")),
    Sym("vllm.v1.worker.gpu.input_batch:InputBatch", why="per-pass request <-> token-row mapping"),
    Sym("vllm.model_executor.layers.attention.attention:Attention.forward", ("query", "key", "value"),
        "the KV cache is read from `Attention.kv_cache` at call time; loops rebind it per visit"),
    Sym("vllm.model_executor.layers.attention.attention:get_attention_context", ("layer_name",),
        "confirms the per-call `attn_layer.kv_cache` lookup the per-visit caches rely on"),
    # graph-mode layer loops (subrun.py)
    Sym(R + ".prepare_attn", ("input_batch",), "graph-mode loops: keep the step's block tables and slot mappings"),
    Sym("vllm.v1.worker.gpu.attn_utils:build_attn_metadata",
        ("attn_groups", "num_reqs", "num_tokens", "query_start_loc_gpu", "query_start_loc_cpu", "max_query_len",
         "seq_lens", "max_seq_len", "block_tables", "slot_mappings", "kv_cache_config", "seq_lens_cpu_upper_bound",
         "positions", "is_prefilling", "rswa_prefix_lens", "req_idx"),
        "graph-mode loops: attention metadata of the eager sub-batch"),
    Sym("vllm.forward_context:set_forward_context", ("attn_metadata", "vllm_config", "num_tokens",
                                                      "cudagraph_runtime_mode", "slot_mapping", "skip_compiled"),
        "graph-mode loops: run the sub-batch through the model's own (uncompiled) forward"),
    Sym("vllm.forward_context:get_forward_context"),
    Sym("vllm.v1.worker.utils:AttentionGroup", attrs=("kernel_block_size",)),
    # graph-mode loops with --enable-lora: the sub-batch maps its own token rows to adapters
    Sym("vllm.v1.worker.lora_model_runner_mixin:LoRAModelRunnerMixin._set_active_loras",
        ("prompt_lora_mapping", "token_lora_mapping", "lora_requests"),
        "graph-mode loops with LoRA: adapter mapping of the sub-batch rows"),
    Sym("vllm.v1.worker.gpu.lora_utils:LoraState.make_lora_inputs",
        ("req_ids", "idx_mapping", "num_scheduled_tokens", "num_logits")),
    Sym("vllm.v1.worker.gpu.lora_utils:LoraState.get_activate_loras", ("req_ids",)),
]

# Fields of the input batch read every pass (checked on the first pass; a missing one stops the engine).
INPUT_BATCH_FIELDS = ("req_ids", "num_reqs", "num_tokens", "num_tokens_after_padding", "query_start_loc_np",
                      "is_prefilling_np", "num_computed_prefill_tokens_np", "num_scheduled_tokens", "prefill_len_np")
# ... and those the graph-mode sub-batch reads (subrun.py)
SUB_BATCH_FIELDS = ("seq_lens", "seq_lens_cpu_upper_bound", "num_computed_tokens_np", "positions", "input_ids",
                    "prompt_lens", "idx_mapping_np", "cu_num_logits_np")

# Decoder-layer call contract per model class: forward parameter names the loop replay relies on.
LAYER_PARAMS = ("positions", "hidden_states")
