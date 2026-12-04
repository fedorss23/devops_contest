import asyncio
import hashlib
import json
import os
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

BACKEND_URLS = [
    u.strip().rstrip("/")
    for u in os.environ.get(
        "BACKENDS",
        "http://127.0.0.1:8001,http://127.0.0.1:8002",
    ).split(",")
    if u.strip()
]

MAX_INFLIGHT = int(os.environ.get("MAX_INFLIGHT", "256"))
AFFINITY_SLACK = float(os.environ.get("AFFINITY_SLACK", "6"))
TOKEN_UNIT = float(os.environ.get("TOKEN_UNIT", "4000"))
HEAVY_TOKENS = int(os.environ.get("HEAVY_TOKENS", "2500"))
HEAVY_BUDGET = int(os.environ.get("HEAVY_BUDGET", "40000"))
DEFAULT_OUT = int(os.environ.get("DEFAULT_OUT_TOKENS", "256"))

MODEL_NAME = os.environ.get("MODEL_NAME", "qwen3-8b")
REWRITE_MODEL = os.environ.get("REWRITE_MODEL", "1") == "1"

MODEL_ALIASES = [
    a.strip()
    for a in os.environ.get("MODEL_ALIASES", "").split(",")
    if a.strip()
]

STICKY_MAX = 50000
ROUTER_VERSION = "v8-sticky-heavy-admission"
DEBUG = os.environ.get("ROUTER_DEBUG") == "1"


class Backend:
    def __init__(self, idx: int, url: str):
        self.idx = idx
        self.url = url
        self.inflight = 0
        self.tok = 0
        self.heavy = 0
        self.total = 0
        self.healthy = False
        self.last_ok = 0.0

    @property
    def load(self) -> float:
        return self.inflight + self.tok / TOKEN_UNIT


class Ticket:
    __slots__ = ("backend", "est", "cost", "heavy")

    def __init__(self, backend, est, cost, heavy):
        self.backend = backend
        self.est = est
        self.cost = cost
        self.heavy = heavy


backends = [Backend(i, u) for i, u in enumerate(BACKEND_URLS)]
client: httpx.AsyncClient = None
sticky: "OrderedDict[int, int]" = OrderedDict()
waiters: "deque" = deque()


def total_inflight() -> int:
    return sum(b.inflight for b in backends)


def affinity_key(body):
    try:
        data = body if isinstance(body, dict) else json.loads(body)
    except Exception:
        return None

    try:
        if "messages" in data:
            parts = []

            for m in data["messages"]:
                role = m.get("role")
                content = m.get("content")

                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)

                if role == "system":
                    parts.append(content)
                elif role == "user":
                    parts.append(content)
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
        "big",
    )


def has_room(b: Backend, cost: int) -> bool:
    return b.heavy == 0 or b.heavy + cost <= HEAVY_BUDGET


def pick(key, cost=None):
    """cost is not None -> тяжёлый запрос: учитывать только карты с местом.
    Возвращает None, если места нет нигде."""
    pool = [b for b in backends if b.healthy] or backends

    if cost is not None:
        pool = [b for b in pool if has_room(b, cost)]
        if not pool:
            return None

    least = min(pool, key=lambda b: b.load)
    chosen = least
    reason = "least_loaded"

    if key is not None:
        idx = sticky.get(key)

        if idx is not None:
            pref = backends[idx]

            if pref in pool and pref.load <= least.load + AFFINITY_SLACK:
                chosen = pref
                reason = "sticky"

        sticky[key] = chosen.idx
        sticky.move_to_end(key)

        while len(sticky) > STICKY_MAX:
            sticky.popitem(last=False)

    if DEBUG:
        print(
            f"[router] selected={chosen.idx} reason={reason} "
            f"loads={[round(b.load, 2) for b in backends]} "
            f"heavy={[b.heavy for b in backends]} waiting={len(waiters)}",
            flush=True,
        )

    return chosen


def reserve(b: Backend, est: int, cost: int, heavy: bool) -> Ticket:
    b.inflight += 1
    b.total += 1
    b.tok += est
    if heavy:
        b.heavy += cost
    return Ticket(b, est, cost, heavy)


def release(t: Ticket):
    b = t.backend
    b.inflight -= 1
    b.tok -= t.est
    if t.heavy:
        b.heavy -= t.cost
        drain()


def drain():
    for item in list(waiters):
        fut, key, est, cost = item

        if fut.done():
            waiters.remove(item)
            continue

        b = pick(key, cost)

        if b is not None:
            waiters.remove(item)
            fut.set_result(reserve(b, est, cost, True))


async def admit(key, est: int, cost: int) -> Ticket:
    heavy = HEAVY_BUDGET > 0 and est >= HEAVY_TOKENS

    if not heavy:
        return reserve(pick(key), est, cost, False)

    b = pick(key, cost)

    if b is not None:
        return reserve(b, est, cost, True)

    fut = asyncio.get_running_loop().create_future()
    item = (fut, key, est, cost)
    waiters.append(item)

    try:
        return await fut
    except asyncio.CancelledError:
        if fut.done() and not fut.cancelled():
            release(fut.result())
        elif item in waiters:
            waiters.remove(item)
        raise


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
        drain()
        await asyncio.sleep(3)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global client

    client = httpx.AsyncClient(
        timeout=httpx.Timeout(None, connect=10.0),
        limits=httpx.Limits(
            max_connections=1024,
            max_keepalive_connections=256,
        ),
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
            "backends": [b.healthy for b in backends],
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
                "owned_by": "vllm",
            }
            for name in [MODEL_NAME]
            + [a for a in MODEL_ALIASES if a != MODEL_NAME]
        ],
    }


@app.get("/router/stats")
async def stats():
    return {
        "version": ROUTER_VERSION,
        "total_inflight": total_inflight(),
        "waiting_heavy": len(waiters),
        "sticky_size": len(sticky),
        "backends": [
            {
                "idx": b.idx,
                "url": b.url,
                "inflight": b.inflight,
                "heavy": b.heavy,
                "load": round(b.load, 2),
                "total": b.total,
                "healthy": b.healthy,
            }
            for b in backends
        ],
    }


class ProxiedResponse(Response):
    def __init__(self, upstream, ticket, status_code, headers):
        self.status_code = status_code
        self.background = None
        self.raw_headers = [
            (k.lower().encode("latin-1"), v.encode("latin-1"))
            for k, v in headers.items()
        ]
        self.upstream = upstream
        self.ticket = ticket
        self.backend = ticket.backend

    async def __call__(self, scope, receive, send):
        released = False

        def do_release():
            nonlocal released

            if not released:
                released = True
                release(self.ticket)

        pump_task = watch_task = None
        t_start = time.time()

        try:
            await send({
                "type": "http.response.start",
                "status": self.status_code,
                "headers": self.raw_headers,
            })

            async def pump():
                async for chunk in self.upstream.aiter_raw():
                    await send({
                        "type": "http.response.body",
                        "body": chunk,
                        "more_body": True,
                    })

                await send({
                    "type": "http.response.body",
                    "body": b"",
                    "more_body": False,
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
                return_when=asyncio.FIRST_COMPLETED,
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
                    flush=True,
                )

        finally:
            do_release()

            for task in (pump_task, watch_task):
                if task is not None and not task.done():
                    task.cancel()

            for task in (pump_task, watch_task):
                if task is not None:
                    try:
                        await task
                    except BaseException:
                        pass

            try:
                await self.upstream.aclose()
            except BaseException:
                pass


def out_tokens(data) -> int:
    if isinstance(data, dict):
        for k in ("max_tokens", "max_completion_tokens"):
            v = data.get(k)
            if isinstance(v, int) and v > 0:
                return v
    return DEFAULT_OUT


async def proxy(request: Request, path: str):
    body = await request.body()

    try:
        data = json.loads(body)
    except Exception:
        data = None

    if (
        REWRITE_MODEL
        and isinstance(data, dict)
        and data.get("model") != MODEL_NAME
    ):
        data["model"] = MODEL_NAME
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")

    if total_inflight() >= MAX_INFLIGHT:
        return JSONResponse(
            {
                "error": {
                    "message": "server is busy, retry later",
                    "type": "rate_limit_exceeded",
                }
            },
            status_code=429,
            headers={"Retry-After": "1"},
        )

    est = len(body) // 3
    cost = est + out_tokens(data)

    ticket = await admit(
        affinity_key(data if isinstance(data, dict) else body),
        est,
        cost,
    )
    b = ticket.backend

    try:
        req = client.build_request(
            "POST",
            b.url + path,
            content=body,
            headers={"content-type": "application/json"},
        )

        upstream = await client.send(req, stream=True)

    except Exception as e:
        release(ticket)

        return JSONResponse(
            {
                "error": {
                    "message": f"backend {b.idx} unavailable: {e!r}",
                    "type": "bad_gateway",
                }
            },
            status_code=502,
        )

    headers = {
        "content-type": upstream.headers.get(
            "content-type",
            "application/json",
        )
    }

    if "text/event-stream" in headers["content-type"]:
        headers["cache-control"] = "no-cache"
        headers["x-accel-buffering"] = "no"

    return ProxiedResponse(upstream, ticket, upstream.status_code, headers)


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
        log_level="warning",
    )