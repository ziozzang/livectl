# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
`vllm.endpoint_plugins` entry point: adds the /livectl/* routes to the API server.
(vLLM only loads endpoint plugins that are named in VLLM_PLUGINS, so start the server with VLLM_PLUGINS=livectl.)

Control calls travel API server -> engine client `collective_rpc` -> engine core -> every worker's `livectl_rpc`.
"""
import json

from livectl_core.http import VirtualModelMiddleware, build_router

RPC = "livectl_rpc"


class LiveCtlEndpoint:
    name = "livectl"
    required_tasks = None

    def __init__(self):
        self._client = None

    async def _rpc(self, payload):
        if self._client is None:
            return [{"ok": False, "error": "no engine client"}]
        res = await self._client.collective_rpc(RPC, args=(json.dumps(payload, ensure_ascii=False),))
        out = []
        for r in res or []:
            try:
                out.append(json.loads(r) if isinstance(r, str) else r)
            except Exception:
                out.append({"ok": False, "error": f"unreadable worker answer: {str(r)[:200]}"})
        return out

    def attach_router(self, app):
        app.include_router(build_router(self._rpc, "vllm"))
        app.add_middleware(VirtualModelMiddleware, engine="vllm")

    async def init_state(self, engine_client, state, args):
        self._client = engine_client


def endpoint():
    return LiveCtlEndpoint()
