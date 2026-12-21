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
  GET    /livectl/virtual_models            registered virtual models
  POST   /livectl/virtual_models            register / replace a virtual model:
                                            {"name": "...", "model": "<served model or LoRA adapter>",
                                             "profile": "<livectl profile>" (optional),
                                             "defaults": {<sampling fields used when the request omits them>}}
  DELETE /livectl/virtual_models/{name}     remove a virtual model

Virtual models (value-level composition, as mlxcel's profile-named models): a request to the OpenAI routes
(/v1/chat/completions, /v1/completions) whose "model" is a registered virtual-model name is rewritten in the HTTP
process before the engine sees it -- "model" becomes the target (the base model or a LoRA adapter the engine
serves), the livectl profile is attached as that request's option, and the defaults fill fields the request does
not set.  The virtual model's profile replaces a profile the request names itself.  /v1/models lists the virtual
models next to the engine's own.  The table lives in the HTTP process (one API server process).
"""
import asyncio
import json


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


VIRTUAL = {}                       # virtual-model name -> {"name", "model", "profile", "defaults"}
_VM_KEYS = {"name", "model", "profile", "defaults", "description"}
REWRITE_PATHS = ("/v1/chat/completions", "/v1/completions")


def _vm_check(spec):
    if not isinstance(spec, dict) or not isinstance(spec.get("name"), str) or not spec["name"]:
        raise ValueError("a virtual model needs a non-empty 'name'")
    unknown = set(spec) - _VM_KEYS
    if unknown:
        raise ValueError(f"virtual model: unknown keys {sorted(unknown)}")
    if not isinstance(spec.get("model"), str) or not spec["model"]:
        raise ValueError("virtual model: 'model' (the served model or LoRA adapter to use) is required")
    if spec.get("profile") is not None and not isinstance(spec["profile"], str):
        raise ValueError("virtual model: 'profile' must be a profile name")
    d = spec.get("defaults") or {}
    if not isinstance(d, dict) or any(k in ("model", "messages", "prompt", "vllm_xargs", "custom_params")
                                      for k in d):
        raise ValueError("virtual model: 'defaults' must be an object of sampling fields")
    return {"name": spec["name"], "model": spec["model"], "profile": spec.get("profile"), "defaults": dict(d),
            "description": spec.get("description")}


def rewrite_body(body, engine):
    """Apply a virtual model to an OpenAI request body (dict).  Returns the virtual model used, or None."""
    vm = VIRTUAL.get(body.get("model")) if isinstance(body, dict) else None
    if vm is None:
        return None
    body["model"] = vm["model"]
    for k, v in vm["defaults"].items():
        body.setdefault(k, v)
    if vm["profile"]:
        key = "vllm_xargs" if engine == "vllm" else "custom_params"
        x = body.get(key)
        x = dict(x) if isinstance(x, dict) else {}
        x["lc_profile"] = vm["profile"]
        body[key] = x
    return vm


class VirtualModelMiddleware:
    """ASGI middleware: rewrites OpenAI requests that name a virtual model, and appends the virtual models to the
    /v1/models listing.  Other requests pass through untouched (their body is not read)."""

    def __init__(self, app, engine):
        self.app, self.engine = app, engine

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not VIRTUAL:
            return await self.app(scope, receive, send)
        path, method = scope.get("path", ""), scope.get("method", "")
        if method == "POST" and path in REWRITE_PATHS:
            chunks, more = [], True
            while more:
                msg = await receive()
                if msg["type"] != "http.request":
                    return await self.app(scope, receive, send)
                chunks.append(msg.get("body", b""))
                more = msg.get("more_body", False)
            raw = b"".join(chunks)
            try:
                body = json.loads(raw) if raw else None
            except Exception:
                body = None
            if isinstance(body, dict) and rewrite_body(body, self.engine) is not None:
                raw = json.dumps(body).encode()
                headers = [(k, v) for k, v in scope.get("headers", []) if k.lower() != b"content-length"]
                headers.append((b"content-length", str(len(raw)).encode()))
                scope = dict(scope, headers=headers)
            sent = [False]

            async def recv():
                if not sent[0]:
                    sent[0] = True
                    return {"type": "http.request", "body": raw, "more_body": False}
                return await receive()
            return await self.app(scope, recv, send)
        if method == "GET" and path == "/v1/models":
            start, parts = [None], []

            async def snd(msg):
                if msg["type"] == "http.response.start":
                    start[0] = msg
                    return
                if msg["type"] == "http.response.body":
                    parts.append(msg.get("body", b""))
                    if msg.get("more_body", False):
                        return
                    raw = b"".join(parts)
                    hdrs = start[0].get("headers", []) if start[0] else []
                    plain_200 = (start[0] or {}).get("status") == 200 and not any(
                        k.lower() == b"content-encoding" for k, _ in hdrs)
                    if plain_200:
                        try:
                            d = json.loads(raw)
                            if isinstance(d, dict) and isinstance(d.get("data"), list):
                                base = (d["data"] or [{}])[0]
                                for vm in VIRTUAL.values():
                                    d["data"].append(
                                        {"id": vm["name"], "object": "model", "created": base.get("created", 0),
                                         "owned_by": "livectl", "root": vm["model"], "parent": vm["model"],
                                         "livectl": {"virtual": True, "profile": vm["profile"]}})
                                raw = json.dumps(d).encode()
                        except Exception:
                            pass
                    st = dict(start[0])
                    st["headers"] = [(k, v) for k, v in st.get("headers", []) if k.lower() != b"content-length"] + \
                        [(b"content-length", str(len(raw)).encode())]
                    await send(st)
                    await send({"type": "http.response.body", "body": raw, "more_body": False})
                    return
                await send(msg)
            return await self.app(scope, receive, snd)
        return await self.app(scope, receive, send)


def build_router(rpc, engine):
    """rpc: async (payload: dict) -> list[dict], one per worker / rank."""
    from fastapi import APIRouter, HTTPException, Request
    from fastapi.responses import JSONResponse, StreamingResponse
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

    @router.get("/virtual_models")
    async def vm_list():
        return {"virtual_models": list(VIRTUAL.values())}

    @router.post("/virtual_models")
    async def vm_register(raw: Request):
        try:
            vm = _vm_check(await raw.json())
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"livectl: {e}")
        if vm["profile"]:
            oks = await call({"op": "list"})
            known = oks[0]["result"]["profiles"]
            names = {p.get("name") if isinstance(p, dict) else p for p in known} if isinstance(known, list) \
                else set(known or ())
            if vm["profile"] not in names:
                raise HTTPException(status_code=400, detail=f"livectl: profile '{vm['profile']}' is not registered")
        VIRTUAL[vm["name"]] = vm
        return {"virtual_model": vm}

    @router.delete("/virtual_models/{name}")
    async def vm_remove(name: str):
        return {"removed": VIRTUAL.pop(name, None) is not None, "name": name}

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
