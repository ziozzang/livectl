# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""The unfused post-FFN norm path (SGLang, Gemma 4 layers without per-layer inputs) is switched on only where
livectl's hooks need it: always for the engine's passes in eager mode and at graph levels that record sites,
and only inside the sub-batch at graph level `off`.  No engine needed.

    python tests/test_unfuse_unit.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
from livectl_core import core as C  # noqa: E402


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = torch.nn.Linear(4, 4)
        self.post_attention_layernorm = torch.nn.LayerNorm(4)
        self.post_feedforward_layernorm = torch.nn.LayerNorm(4)
        self.per_layer_input_gate = None
        self.has_ple = False


class Model(torch.nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.layers = torch.nn.ModuleList([Layer() for _ in range(n)])


def flags(m):
    return [layer.has_ple for layer in m.layers]


def main():
    m = Model()
    C.UNFUSED.update(mods=[], main=True)            # eager mode / recording levels
    C.Core._find_sites(m)
    assert flags(m) == [True] * 3, flags(m)
    m2 = Model()
    C.UNFUSED.update(mods=[], main=False)           # graph level off: the engine keeps its fused kernel
    C.Core._find_sites(m2)
    assert flags(m2) == [False] * 3, flags(m2)
    C.Core._find_sites(m2)                          # a second controller on the same model (the sub-batch's)
    assert flags(m2) == [False] * 3 and len(C.UNFUSED["mods"]) == 3
    C.set_unfused(True)                             # inside the sub-batch
    assert flags(m2) == [True] * 3
    C.set_unfused(C.UNFUSED["main"])
    assert flags(m2) == [False] * 3
    m3 = Model()
    m3.layers[0].per_layer_input_gate = torch.nn.Linear(4, 4)   # a layer with per-layer inputs is never touched
    C.UNFUSED.update(mods=[], main=True)
    C.Core._find_sites(m3)
    assert flags(m3) == [False, True, True], flags(m3)
    os.environ["LIVECTL_SGL_UNFUSE"] = "0"
    m4 = Model()
    C.UNFUSED.update(mods=[], main=True)
    C.Core._find_sites(m4)
    assert flags(m4) == [False] * 3
    print("ok: unfused path scoped as intended")


if __name__ == "__main__":
    main()
