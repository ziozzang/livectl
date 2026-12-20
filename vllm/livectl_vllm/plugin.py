# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
`vllm.general_plugins` entry point.  vLLM calls `register()` once in every process (API server, engine core,
workers).  It first checks that the running vLLM is one this adapter knows (version range and every internal
symbol it touches) and raises `IncompatibleEngine` otherwise -- a mismatch is never silently ignored.

Request example:
  POST /v1/completions {"prompt": "...", "vllm_xargs": {"lc_profile": "joy_guard", "lc_id": "r1", "lc_control": 1}}
"""
import logging

from livectl_core import compat as _compat

from .compat import SYMBOLS, TESTED

log = logging.getLogger("livectl")
_STATE = {"report": None}


def register():
    if _STATE["report"] is None:
        import vllm
        _STATE["report"] = _compat.check("vLLM", vllm.__version__, TESTED, SYMBOLS)
        log.info("livectl: vLLM %s accepted (%d internal symbols checked)", vllm.__version__, len(SYMBOLS))
    from . import patches
    patches.apply_all()
    patches.CORE.info["compat"] = _STATE["report"]
