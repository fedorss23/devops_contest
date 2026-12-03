
import asyncio
import hashlib
import json
import os
import time
from collections import OrderedDict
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
# в единицах "load" (см. Backend.load): насколько можно отклониться от
# наименее загруженной карты ради prefix-кэша диалога
AFFINITY_SLACK = float(os.environ.get("AFFINITY_SLACK", "6"))
MODEL_NAME = os.environ.get("MODEL_NAME", "qwen3-8b")
REWRITE_MODEL = os.environ.get("REWRITE_MODEL", "1") == "1"
MODEL_ALIASES = [
    a.strip()
    for a in os.environ.get("MODEL_ALIASES", "").split(",")
    if a.strip()
]
 
# Индексы бэкендов со спекулятивным декодированием (напр. "0" = GPU0).
SPEC_IDX = {
    int(x) for x in os.environ.get("SPEC_BACKENDS", "").split(",") if x.strip()
}
# Spec-бэкенд используется, только если ВМЕСТЕ с этим запросом в полёте
# не больше LOW_LOAD запросов (т.е. inflight <= LOW_LOAD).
LOW_LOAD = int(os.environ.get("LOW_LOAD", "2"))
# При высокой нагрузке spec-карта считается "тяжелее", чтобы ей доставалось
# меньше запросов (spec на большом батче вредит).
SPEC_PENALTY = float(os.environ.get("SPEC_PENALTY", "1.3"))
# Сколько оценочных токенов промпта приравнивается к одному запросу в load.
TOKEN_UNIT = float(os.environ.get("TOKEN_UNIT", "4000"))
STICKY_MAX = 50000
 
ROUTER_VERSION = "v5-sticky-lowload-spec"
DEBUG = os.environ.get("ROUTER_DEBUG") == "1"
 
 
class Backend:
    def __init__(self, idx: int, url: str):
        self.idx = idx
        self.url = url
        self.inflight = 0
        self.tok = 0  # оценка токенов промптов в полёте
        self.total = 0
        self.healthy = False
        self.last_ok = 0.0
        self.spec = idx in SPEC_IDX
 
    @property
    def load(self) -> float:
        l = self.inflight + self.tok / TOKEN_UNIT
        return l * SPEC_PENALTY if self.spec else l
 
 
backends = [Backend(i, u) for i, u in enumerate(BACKEND_URLS)]
client: httpx.AsyncClient = None
sticky: "OrderedDict[int, int]" = OrderedDict()  # ключ диалога -> idx бэкенда
 
 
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
 
 
def pick(key):
    pool = [b for b in backends if b.healthy] or backends
    least = min(pool, key=lambda b: b.load)
    chosen = None
 
    # 1) Малая нагрузка -> карта со spec-декодированием.
    if SPEC_IDX and total_inflight() < LOW_LOAD:
        spec = [b for b in pool if b.spec]
        if spec:
            chosen = min(spec, key=lambda b: b.load)
 
    # 2) Диалог уже обслуживался -> та же карта (prefix-кэш), если она
    #    не сильно перегружена относительно самой свободной.
    if chosen is None and key is not None:
        idx = sticky.get(key)
        if idx is not None:
            pref = backends[idx]
            if pref in pool and pref.load <= least.load + AFFINITY_SLACK:
                chosen = pref
 
    # 3) Новый диалог / документ -> наименее загруженная карта (не по хэшу).
    if chosen is None:
        chosen = least
 
    if key is not None:
        sticky[key] = chosen.idx
        sticky.move_to_end(key)
        while len(sticky) > STICKY_MAX:
            sticky.popitem(last=False)
 
    return chosen
 
 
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
        "sticky_size": len(sticky),
        "backends": [
            {
                "idx": b.idx,
                "url": b.url,
                "inflight": b.inflight,
                "load": round(b.load, 2),
                "total": b.total,
                "healthy": b.healthy,
                "spec": b.spec,
            }
            for b in backends
        ],
    }
 
 
class ProxiedResponse(Response):
    def __init__(self, upstream, backend, status_code, headers, est):
        self.status_code = status_code
        self.background = None
        self.raw_headers = [
            (k.lower().encode("latin-1"), v.encode("latin-1"))
            for k, v in headers.items()
        ]
        self.upstream = upstream
        self.backend = backend
        self.est = est
 
    async def __call__(self, scope, receive, send):
        released = False
 
        def release():
            nonlocal released
 
            if not released:
                released = True
                self.backend.inflight -= 1
                self.backend.tok -= self.est
 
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
            release()
 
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
 
    est = len(body) // 3  # грубая оценка токенов промпта
    b = pick(affinity_key(data if isinstance(data, dict) else body))
    b.inflight += 1
    b.total += 1
    b.tok += est
 
    try:
        req = client.build_request(
            "POST",
            b.url + path,
            content=body,
            headers={"content-type": "application/json"},
        )
 
        upstream = await client.send(req, stream=True)
 
    except Exception as e:
        b.inflight -= 1
        b.tok -= est
 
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
 
    return ProxiedResponse(upstream, b, upstream.status_code, headers, est)
 
 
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