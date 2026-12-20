# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""How livectl re-runs a vLLM decoder layer and rebinds its KV cache (used by layer looping)."""
import inspect
import re

import torch

from .compat import LAYER_PARAMS

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)$")
_OWNER_RE = re.compile(r"layers\.(\d+)\.")


class VllmLayers:
    """Layer adapter for vLLM decoder layers called as `layer(positions, hidden_states, ...) -> (hidden, _)`.

    KV cache: vLLM's attention reads `Attention.kv_cache` at call time, so a repeat visit simply points that
    attribute at its own tensor (same shape, hence the same block addressing) for the duration of the call.
    A KV-shared layer (Gemma 4) has its own `Attention` object bound to the tensor of the layer it shares with.
    Inputs are not modified in place by vLLM layers, so nothing has to be cloned.
    """

    def __init__(self, model):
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
        self.attn, self._owner = [], []
        for i, layer in enumerate(self.layers):
            params = inspect.signature(layer.forward).parameters
            miss = [p for p in LAYER_PARAMS if p not in params]
            if miss or list(params)[:2] != list(LAYER_PARAMS):
                raise RuntimeError(f"livectl: {type(layer).__name__}.forward{tuple(params)} does not start with "
                                   f"{LAYER_PARAMS}; this vLLM model implementation is not supported for layer loops")
            attn = getattr(layer.self_attn, "attn", None)
            if attn is None or not hasattr(attn, "kv_cache") or not hasattr(attn, "kv_sharing_target_layer_name"):
                raise RuntimeError(f"livectl: layer {i} has no `self_attn.attn` with `kv_cache` / "
                                   f"`kv_sharing_target_layer_name` (vLLM attention layout changed)")
            self.attn.append(attn)
            tgt = attn.kv_sharing_target_layer_name
            if tgt:
                m = _OWNER_RE.search(tgt)
                if not m:
                    raise RuntimeError(f"livectl: cannot parse KV-sharing target '{tgt}'")
                self._owner.append(int(m.group(1)))
            else:
                self._owner.append(i)
        self._saved = {}
        self._checked = False

    def owner(self, L):
        return self._owner[L]

    def get_h(self, args, kwargs):
        return args[1] if len(args) > 1 else kwargs["hidden_states"]

    def call(self, module, args, kwargs, x, consume):
        if len(args) > 1:
            out = module(args[0], x, *args[2:], **kwargs)
        else:
            out = module(*args, **dict(kwargs, hidden_states=x))
        return out[0] if isinstance(out, (tuple, list)) else out

    def out_h(self, out):
        return out[0] if isinstance(out, (tuple, list)) else out

    def wrap_out(self, out, h, kwargs):
        return (h,) + tuple(out[1:]) if isinstance(out, (tuple, list)) else h

    def keep(self, t):
        return t

    def _check(self):
        for i, a in enumerate(self.attn):
            if a.kv_cache is None or not isinstance(a.kv_cache, torch.Tensor) or a.kv_cache.numel() == 0:
                raise RuntimeError("livectl: the engine's KV cache is not bound yet (or is not a single tensor per "
                                   "layer); per-visit caches cannot be created")
            o = self._owner[i]
            if o != i and a.kv_cache.data_ptr() != self.attn[o].kv_cache.data_ptr():
                raise RuntimeError(f"livectl: KV-shared layer {i} is not bound to the cache of layer {o}")
        self._checked = True

    def cache_bytes(self, L):
        if not self._checked:
            self._check()
        c = self.attn[L].kv_cache
        return c.numel() * c.element_size()

    def alloc(self, L):
        if not self._checked:
            self._check()
        return torch.zeros_like(self.attn[L].kv_cache)

    def free(self, handle):
        del handle

    def bind(self, L, handle):
        a = self.attn[L]
        if handle is None:
            if L in self._saved:
                a.kv_cache = self._saved.pop(L)
        else:
            if L not in self._saved:
                self._saved[L] = a.kv_cache
            a.kv_cache = handle
