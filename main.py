import asyncio
import hashlib
import json
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

BACKEND_URLS = [
    u.strip().rstrip("/")
    for u in os.environ.get("BACKENDS", "http://127.0.0.1:8001,http://127.0.0.1:8002").split(",")
    if u.strip()
]

SPEC_BACKEND = int(os.environ.get("SPEC_BACKEND", "1"))
SPEC_LOAD_MAX = int(os.environ.get("SPEC_LOAD_MAX", "1"))
MAX_INFLIGHT = int(os.environ.get("MAX_INFLIGHT", "256"))
AFFINITY_SLACK = int(os.environ.get("AFFINITY_SLACK", "6"))
MODEL_NAME = os.environ.get("MODEL_NAME", "qwen3-8b")
REWRITE_MODEL = os.environ.get("REWRITE_MODEL", "1") == "1"
MODEL_ALIASES = [a.strip() for a in os.environ.get("MODEL_ALIASES", "").split(",") if a.strip()]
ROUTER_VERSION = "v3-model-rewrite"
DEBUG = os.environ.get("ROUTER_DEBUG") == "1"


class Backend:
    def __init__(self, idx: int, url: str):
        self.idx = idx
        self.url = url
        self.inflight = 0
        self.total = 0
        self.healthy = False
        self.last_ok = 0.0


backends = [Backend(i, u) for i, u in enumerate(BACKEND_URLS)]
client: httpx.AsyncClient = None


def total_inflight() -> int:
    return sum(b.inflight for b in backends)


def affinity_key(body: bytes):
    try:
        data = body if isinstance(body, dict) else json.loads(body)
    except Exception:
        return None

    try:
        if "messages" in data:
            parts = []
            seen_user = False

            for m in data["messages"]:
                role = m.get("role")
                content = m.get("content")

                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)

                if role == "system":
                    parts.append(content)
                elif role == "user" and not seen_user:
                    parts.append(content)
                    seen_user = True
                    break

            text = "\x00".join(parts)
        else:
            p = data.get("prompt", "")
            text = p if isinstance(p, str) else json.dumps(p)
            text = text[:512]

    except Exception:
        return None

    if not text:
        return None

    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(),
        "big"
    )


def pick(key):
    pool = [b for b in backends if b.healthy] or backends

    if 0 <= SPEC_BACKEND < len(backends):
        spec = backends[SPEC_BACKEND]

        if spec in pool and total_inflight() < SPEC_LOAD_MAX:
            return spec

    least = min(pool, key=lambda b: b.inflight)

    if key is not None:
        pref = pool[key % len(pool)]

        if pref.inflight <= least.inflight + AFFINITY_SLACK:
            return pref

    return least


async def health_loop():
    async def check(b: Backend):
        try:
            r = await client.get(b.url + "/health", timeout=5.0)
            ok = r.status_code == 200
        except Exception:
            ok = False

        if ok:
            b.last_ok = time.time()

        b.healthy = (time.time() - b.last_ok) < 60

    while True:
        await asyncio.gather(*(check(b) for b in backends))
        await asyncio.sleep(3)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global client

    client = httpx.AsyncClient(
        timeout=httpx.Timeout(None, connect=10.0),
        limits=httpx.Limits(max_connections=1024, max_keepalive_connections=256),
    )

    task = asyncio.create_task(health_loop())

    yield

    task.cancel()
    await client.aclose()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    ok = all(b.healthy for b in backends)

    return JSONResponse(
        {
            "status": "ok" if ok else "unavailable",
            "backends": [b.healthy for b in backends]
        },
        status_code=200 if ok else 503,
    )


@app.get("/v1/models")
async def models():
    return {
        "object": "list",
        "data": [
            {
                "id": name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "vllm"
            }
            for name in [MODEL_NAME] + [a for a in MODEL_ALIASES if a != MODEL_NAME]
        ],
    }


@app.get("/router/stats")
async def stats():
    return {
        "version": ROUTER_VERSION,
        "total_inflight": total_inflight(),
        "backends": [
            {
                "idx": b.idx,
                "url": b.url,
                "inflight": b.inflight,
                "total": b.total,
                "healthy": b.healthy
            }
            for b in backends
        ],
    }


class ProxiedResponse(Response):
    def __init__(self, upstream, backend, status_code, headers):
        self.status_code = status_code
        self.background = None
        self.raw_headers = [
            (k.lower().encode("latin-1"), v.encode("latin-1"))
            for k, v in headers.items()
        ]
        self.upstream = upstream
        self.backend = backend

    async def __call__(self, scope, receive, send):
        released = False

        def release():
            nonlocal released

            if not released:
                released = True
                self.backend.inflight -= 1

        pump_task = watch_task = None
        t_start = time.time()

        try:
            await send({
                "type": "http.response.start",
                "status": self.status_code,
                "headers": self.raw_headers
            })

            async def pump():
                async for chunk in self.upstream.aiter_raw():
                    await send({
                        "type": "http.response.body",
                        "body": chunk,
                        "more_body": True
                    })

                await send({
                    "type": "http.response.body",
                    "body": b"",
                    "more_body": False
                })

            async def watch():
                while True:
                    msg = await receive()

                    if msg["type"] == "http.disconnect":
                        return

            pump_task = asyncio.ensure_future(pump())
            watch_task = asyncio.ensure_future(watch())

            done, _ = await asyncio.wait(
                {pump_task, watch_task},
                return_when=asyncio.FIRST_COMPLETED
            )

            if DEBUG:
                reason = (
                    "Client disconnected"
                    if watch_task in done
                    else "Backend finished responding"
                )

                print(
                    f"[router] Request to backend {self.backend.idx} "
                    f"completed in {time.time() - t_start:.2f}s: {reason}",
                    flush=True
                )

        finally:
            release()

            for t in (pump_task, watch_task):
                if t is not None and not t.done():
                    t.cancel()

            for t in (pump_task, watch_task):
                if t is not None:
                    try:
                        await t
                    except BaseException:
                        pass

            try:
                await self.upstream.aclose()
            except BaseException:
                pass


async def proxy(request: Request, path: str):
    body = await request.body()

    try:
        data = json.loads(body)
    except Exception:
        data = None

    if REWRITE_MODEL and isinstance(data, dict) and data.get("model") != MODEL_NAME:
        data["model"] = MODEL_NAME
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")

    if total_inflight() >= MAX_INFLIGHT:
        return JSONResponse(
            {
                "error": {
                    "message": "server is busy, retry later",
                    "type": "rate_limit_exceeded"
                }
            },
            status_code=429,
            headers={"Retry-After": "1"},
        )

    b = pick(affinity_key(data if isinstance(data, dict) else body))
    b.inflight += 1
    b.total += 1

    try:
        req = client.build_request(
            "POST",
            b.url + path,
            content=body,
            headers={"content-type": "application/json"}
        )

        upstream = await client.send(req, stream=True)

    except Exception as e:
        b.inflight -= 1

        return JSONResponse(
            {
                "error": {
                    "message": f"backend {b.idx} unavailable: {e!r}",
                    "type": "bad_gateway"
                }
            },
            status_code=502,
        )

    headers = {
        "content-type": upstream.headers.get("content-type", "application/json")
    }

    if "text/event-stream" in headers["content-type"]:
        headers["cache-control"] = "no-cache"
        headers["x-accel-buffering"] = "no"

    return ProxiedResponse(upstream, b, upstream.status_code, headers)


@app.post("/v1/chat/completions")
async def chat(request: Request):
    return await proxy(request, "/v1/chat/completions")


@app.post("/v1/completions")
async def completions(request: Request):
    return await proxy(request, "/v1/completions")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        log_level="warning"
    )