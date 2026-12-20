# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""How livectl re-runs an SGLang decoder layer and rebinds its KV buffers (used by layer looping)."""
import inspect
import re

import torch

from .compat import LAYER_PARAMS

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)$")


class SglLayers:
    """Layer adapter for SGLang decoder layers called as
    `layer(positions=, hidden_states=, per_layer_input=, forward_batch=) -> hidden`.

    Residual stream: SGLang keeps the state that flows between layers in `forward_batch.residual_stream` and
    checks that the tensor a layer receives is the very object the stream holds.  A layer's add+norm kernel also
    updates that tensor *in place*.  So (1) a tensor is handed to a layer through the official accessor
    `residual_batch.set_written`, and (2) anything that must survive a layer call is cloned first.

    KV cache: the pool keeps one key and one value buffer per layer in a list that the attention backend indexes
    at call time (`pool.get_key_buffer(layer_id)` / `set_kv_buffer`).  A repeat visit swaps its own buffers into
    that list slot for the duration of the call.  A KV-shared layer (Gemma 4) uses the slot of the layer it
    shares with (`RadixAttention.layer_id` is that layer's id).
    """

    def __init__(self, model, runner):
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
        self._rb = residual_batch
        names = [n for n, _ in model.named_modules()]
        need_lm = any("language_model" in n for n in names)
        found = {}
        for name, mod in model.named_modules():
            m = _LAYER_RE.search(name)
            if m and (not need_lm or "language_model" in name) and hasattr(mod, "self_attn"):
                found.setdefault(int(m.group(1)), mod)
        idx = sorted(found)
        if not idx or idx != list(range(len(idx))):
            raise RuntimeError(f"livectl: decoder layers 'layers.<n>' not found as a contiguous list (got {idx[:5]}...)")
        self.layers = [found[i] for i in idx]
        self._owner = []
        for i, layer in enumerate(self.layers):
            params = inspect.signature(layer.forward).parameters
            miss = [p for p in LAYER_PARAMS if p not in params]
            if miss:
                raise RuntimeError(f"livectl: {type(layer).__name__}.forward lacks {miss}; this SGLang model "
                                   f"implementation is not supported for layer loops")
            attn = getattr(layer.self_attn, "attn", None)
            if attn is None or not hasattr(attn, "layer_id"):
                raise RuntimeError(f"livectl: layer {i} has no `self_attn.attn.layer_id` (SGLang attention layout changed)")
            self._owner.append(int(attn.layer_id))
        self.pool = getattr(runner, "token_to_kv_pool", None)
        self._saved = {}
        self._slots = {}

    def owner(self, L):
        return self._owner[L]

    def get_h(self, args, kwargs):
        return kwargs["hidden_states"] if "hidden_states" in kwargs else args[1]

    def call(self, module, args, kwargs, x, consume):
        fb = kwargs["forward_batch"]
        inp = self._rb.set_written(x if consume else x.clone(), fb)
        kw = dict(kwargs, hidden_states=inp)
        if "capture_output" in kw:
            kw["capture_output"] = None
        out = module(*args, **kw)
        if not isinstance(out, torch.Tensor):
            raise RuntimeError("livectl: an SGLang decoder layer returned a non-tensor; layer loops are not supported "
                               "for this model implementation")
        return self._rb.snapshot(out, fb) if not self._plain(out, fb) else out

    def _plain(self, out, fb):
        st = getattr(fb, "residual_stream", None)
        return st is not None and st.pending is None and st.residual is out

    def out_h(self, out):
        return out

    def wrap_out(self, out, h, kwargs):
        return self._rb.set_written(h, kwargs["forward_batch"])

    def keep(self, t):
        return t.clone()

    def _slot(self, L):
        o = self._owner[L]
        s = self._slots.get(o)
        if s is None:
            pool = self.pool
            if pool is None:
                raise RuntimeError("livectl: the SGLang KV pool was not found on the model runner")
            if hasattr(pool, "layers_mapping"):          # hybrid full / sliding-window pool
                i, is_swa = pool.layers_mapping[o]
                sub = pool.swa_kv_pool if is_swa else pool.full_kv_pool
            else:
                sub, i = pool, o - int(getattr(pool, "start_layer", 0) or 0)
            for name in ("k_buffer", "v_buffer"):
                buf = getattr(sub, name, None)
                if buf is None or not isinstance(buf[i], torch.Tensor):
                    raise RuntimeError(f"livectl: KV pool {type(sub).__name__} has no per-layer `{name}` tensors; "
                                       f"this pool type is not supported for layer loops")
                if not isinstance(buf, list):
                    setattr(sub, name, list(buf))
            s = self._slots[o] = (sub, i)
        return s

    def cache_bytes(self, L):
        sub, i = self._slot(L)
        return sum(b.numel() * b.element_size() for b in (sub.k_buffer[i], sub.v_buffer[i]))

    def alloc(self, L):
        sub, i = self._slot(L)
        return (torch.zeros_like(sub.k_buffer[i]), torch.zeros_like(sub.v_buffer[i]))

    def free(self, handle):
        del handle

    def bind(self, L, handle):
        sub, i = self._slot(L)
        key = (id(sub), i)
        if handle is None:
            if key in self._saved:
                sub.k_buffer[i], sub.v_buffer[i] = self._saved.pop(key)
        else:
            if key not in self._saved:
                self._saved[key] = (sub.k_buffer[i], sub.v_buffer[i])
            sub.k_buffer[i], sub.v_buffer[i] = handle
