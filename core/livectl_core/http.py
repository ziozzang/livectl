# Copyright 2026 Jioh Jung, Sungkyunkwan University
# SPDX-License-Identifier: Apache-2.0
"""
livectl_core.http -- HTTP routes shared by both engines (FastAPI).

An engine adapter only supplies `rpc(payload) -> [one result dict per worker]`.

  GET    /livectl/status                    per-worker state (hooks, self-test, profiles, loop caches, live requests)
  GET    /livectl/profiles                  registered profiles
  POST   /livectl/profiles                  register / replace a profile (body = profile JSON); applies to new requests
  DELETE /livectl/profiles/{name}           remove a profile
  POST   /livectl/control                   live control {"id": "<lc_id>", "set": {"gain": 0, "vectors": {...},
                                            "rules": {...}, "loops": {...}, "stop": true}}
  GET    /livectl/requests/{id}             per-step record of a request (probe values, injections, rules, loops, scores)
  GET    /livectl/requests/{id}/stream      the same record as server-sent events while the request is generating
"""
import asyncio
import json

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse


def _merge(results):
    oks = [r for r in results if r.get("ok")]
    errs = [r.get("error") for r in results if not r.get("ok")]
    return oks, errs


def _named(rec, summ):
    step, ph, z, inj, active, cf = rec[:6]
    d = {"step": step, "phase": ph, "z": dict(zip(summ.get("monitors", []), z)), "inject_sites": inj,
         "rules_on": [summ["rules"][i] for i in active], "coef": dict(zip(summ.get("vectors", []), cf))}
    if len(rec) > 6:
        d.update(rec[6])
    return d


def build_router(rpc, engine):
    """rpc: async (payload: dict) -> list[dict], one per worker / rank."""
    router = APIRouter(prefix="/livectl")

    async def call(payload):
        res = await rpc(payload)
        oks, errs = _merge(res)
        if errs:
            # detail must be a string (SGLang's error handler only accepts strings)
            raise HTTPException(status_code=400, detail="livectl: " + "; ".join(str(e) for e in errs))
        if not oks:
            raise HTTPException(status_code=503, detail="livectl: no worker answered")
        return oks

    @router.get("/status")
    async def status():
        oks = await call({"op": "status"})
        return {"engine": engine, "workers": [dict(o["result"], rank=o.get("rank")) for o in oks]}

    @router.get("/profiles")
    async def profiles():
        oks = await call({"op": "list"})
        return {"workers": len(oks), "profiles": oks[0]["result"]["profiles"],
                "consistent": len({json.dumps(o["result"]["profiles"], sort_keys=True) for o in oks}) == 1}

    @router.post("/profiles")
    async def register(raw: Request):
        spec = await raw.json()
        oks = await call({"op": "register", "spec": spec})
        digests = {o["result"]["digest"] for o in oks}
        return {"workers": len(oks), "consistent": len(digests) == 1, "profile": oks[0]["result"],
                "ranks": [o.get("rank") for o in oks]}

    @router.delete("/profiles/{name}")
    async def unregister(name: str):
        oks = await call({"op": "unregister", "name": name})
        return {"workers": len(oks), "removed": all(o["result"]["removed"] for o in oks), "name": name}

    @router.post("/control")
    async def control(raw: Request):
        body = await raw.json()
        if "id" not in body:
            raise HTTPException(status_code=400, detail="livectl: 'id' is required")
        oks = await call({"op": "control", "id": body["id"], "set": body.get("set") or {}})
        # pick the answer of the worker that holds the request (other replicas answer "not started yet")
        rs = [o["result"] for o in oks]
        r = next((x for x in rs if x.get("requests")), None) or next((x for x in rs if not x.get("success")), None) or rs[0]
        r["workers"] = len(oks)
        return JSONResponse(r, status_code=200 if r.get("success") else 409)

    @router.get("/requests/{rid}")
    async def trace(rid: str, cursor: int = 0, raw: int = 0):
        oks = await call({"op": "trace", "id": rid, "cursor": cursor})
        r = next((o["result"] for o in oks if o["result"].get("found", True)), oks[0]["result"])
        if not r.get("found", True):
            raise HTTPException(status_code=404, detail="livectl: no such request")
        if not raw and "trace" in r:
            r["trace"] = [_named(x, r) for x in r["trace"]]
        return r

    @router.get("/requests/{rid}/stream")
    async def stream(rid: str, wait: float = 30.0, poll: float = 0.05):
        async def gen():
            cursor, waited = 0, 0.0
            while True:
                res = await rpc({"op": "trace", "id": rid, "cursor": cursor})
                r = next((o["result"] for o in res if o.get("ok") and o["result"].get("found", True)), None)
                if r is None:
                    waited += poll
                    if waited > wait:
                        yield "event: error\ndata: " + json.dumps({"message": "request not found"}) + "\n\n"
                        return
                    await asyncio.sleep(poll)
                    continue
                for rec in r.get("trace", []):
                    yield "data: " + json.dumps(_named(rec, r), ensure_ascii=False) + "\n\n"
                cursor = r.get("cursor", cursor)
                if r.get("finished"):
                    end = {k: r.get(k) for k in ("id", "profile", "steps", "blocked", "block_step", "block_by", "failed",
                                                 "events", "adaptive_loop")}
                    yield "event: done\ndata: " + json.dumps(end, ensure_ascii=False) + "\n\n"
                    return
                await asyncio.sleep(poll)
        return StreamingResponse(gen(), media_type="text/event-stream")

    return router
