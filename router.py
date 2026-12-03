import asyncio
import hashlib
import json
import logging
import math
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

log = logging.getLogger('router')


def number(name, default, cast=int, minimum=1):
    value = cast(os.getenv(name, str(default)))
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f'{name} must be finite and >= {minimum}')
    return value


@dataclass
class Backend:
    idx: int
    url: str
    capacity: int
    speculative: bool = False
    inflight: int = 0
    total: int = 0
    errors: int = 0
    healthy: bool = False
    last_ok: float = 0
    epoch: int = 0

    def available(self, ttl):
        return self.healthy and time.monotonic() - self.last_ok <= ttl

    def fail(self):
        self.healthy = False
        self.epoch += 1


def affinity_key(data):
    """Approximate prefix locality, not tokenization or answer caching."""
    if isinstance(data.get('messages'), list):
        parts = []
        for message in data['messages']:
            if not isinstance(message, dict):
                break
            if message.get('role') in ('system', 'user'):
                parts.append(message.get('content'))
                if message.get('role') == 'user':
                    break
            else:
                break
        value = json.dumps(parts, ensure_ascii=True) if parts else ''
    else:
        value = json.dumps(data.get('prompt', ''), ensure_ascii=True)
    if not value:
        return None
    return int.from_bytes(hashlib.blake2b(value[:2048].encode(), digest_size=8).digest(), 'big')


class Router:
    def __init__(self):
        urls = [s.strip().rstrip('/') for s in os.getenv('BACKENDS', 'http://127.0.0.1:8001,http://127.0.0.1:8002').split(',') if s.strip()]
        if not urls or len(set(urls)) != len(urls):
            raise ValueError('BACKENDS must contain distinct URLs')
        for url in urls:
            u = urlsplit(url)
            if u.scheme not in ('http', 'https') or not u.hostname or u.username or u.password or u.path or u.query or u.fragment:
                raise ValueError('BACKENDS must contain HTTP(S) origins')
            _ = u.port
        caps = [int(x) for x in os.getenv('BACKEND_CAPS', ','.join('64' for _ in urls)).split(',')]
        spec = {int(x) for x in os.getenv('SPEC_BACKENDS', '1' if len(urls) > 1 else '').split(',') if x.strip()}
        if len(caps) != len(urls) or min(caps) < 1 or not spec <= set(range(len(urls))):
            raise ValueError('Invalid BACKEND_CAPS or SPEC_BACKENDS')
        self.backends = [Backend(i, url, caps[i], i in spec) for i, url in enumerate(urls)]
        self.max_inflight = number('MAX_INFLIGHT', sum(caps))
        self.low_load = number('LOW_LOAD', 1, minimum=0)
        self.slack = number('AFFINITY_SLACK', 0, minimum=0)
        self.ttl = number('HEALTH_TTL', 8, float)
        self.interval = number('HEALTH_INTERVAL', 2, float)
        self.health_timeout = number('HEALTH_TIMEOUT', 2, float)
        self.deadline = number('REQUEST_TIMEOUT', 900, float)
        self.body_limit = number('MAX_BODY_BYTES', 2 * 1024 * 1024)
        self.output_limit = number('MAX_OUTPUT_TOKENS', 8192)
        self.model = os.getenv('MODEL_NAME', 'qwen3-8b')
        self.aliases = [x.strip() for x in os.getenv('MODEL_ALIASES', '').split(',') if x.strip()]
        self.rewrite = os.getenv('REWRITE_MODEL', '1') == '1'
        self.policy = os.getenv('ROUTING_POLICY', 'adaptive')
        if self.policy not in ('adaptive', 'least', 'round_robin'):
            raise ValueError('Invalid ROUTING_POLICY')
        self.cursor = 0
        self.rejected = 0
        self.completed = 0
        self.disconnected = 0
        self.decision_seconds = 0.0
        self.client = None
        self.health_client = None

    def total(self):
        return sum(b.inflight for b in self.backends)

    def reserve(self, key):
        # No await between selection and reservation: atomic within one event loop.
        ready = [b for b in self.backends if b.available(self.ttl)]
        if not ready:
            return None, 503
        pool = [b for b in ready if b.inflight < b.capacity]
        if not pool or self.total() >= self.max_inflight:
            self.rejected += 1
            return None, 429
        order = lambda b: (b.idx - self.cursor) % len(self.backends)
        least = min(pool, key=lambda b: (b.inflight / b.capacity, order(b)))
        if self.policy == 'round_robin':
            chosen = min(pool, key=order)
        elif self.policy == 'adaptive' and self.total() < self.low_load and any(b.speculative for b in pool):
            chosen = min((b for b in pool if b.speculative), key=lambda b: (b.inflight, order(b)))
        else:
            chosen = least
            if key is not None:
                preferred = self.backends[key % len(self.backends)]
                if preferred in pool and preferred.inflight / preferred.capacity <= least.inflight / least.capacity + self.slack / preferred.capacity:
                    chosen = preferred
        self.cursor = (chosen.idx + 1) % len(self.backends)
        chosen.inflight += 1
        chosen.total += 1
        return chosen, 200

    async def check(self, b):
        epoch = b.epoch
        try:
            r = await self.health_client.get(b.url + '/health')
            ok = r.status_code == 200
        except httpx.HTTPError:
            ok = False
        if epoch != b.epoch:
            return
        b.healthy = ok
        if ok:
            b.last_ok = time.monotonic()

    async def health_loop(self):
        while True:
            await asyncio.gather(*(self.check(b) for b in self.backends))
            await asyncio.sleep(self.interval)


def error(code, message):
    kind = {400:'invalid_request_error', 413:'invalid_request_error', 429:'rate_limit_exceeded', 502:'bad_gateway', 503:'service_unavailable', 504:'timeout'}.get(code, 'server_error')
    return JSONResponse({'error': {'message': message, 'type': kind}}, status_code=code, headers={'Retry-After':'1'} if code == 429 else None)


class ProxiedResponse(Response):
    """Owns the complete upstream lifetime, including waiting for headers."""
    def __init__(self, router, path, body, key):
        super().__init__(content=b'')
        self.router, self.path, self.body, self.key = router, path, body, key

    async def __call__(self, scope, receive, send):
        r = self.router
        start = time.monotonic()
        b, code = r.reserve(self.key)
        r.decision_seconds += time.monotonic() - start
        if b is None:
            await error(code, 'server is busy, retry later' if code == 429 else 'no ready backend')(scope, receive, send)
            return
        upstream = None
        started = False

        async def pump():
            nonlocal upstream, started
            try:
                async with asyncio.timeout(r.deadline):
                    req = r.client.build_request('POST', b.url + self.path, content=self.body, headers={'content-type':'application/json','accept-encoding':'identity'})
                    upstream = await r.client.send(req, stream=True)
                    if upstream.status_code >= 500:
                        b.errors += 1
                        # An OOM may return 500 while /health is still 200.
                        if upstream.status_code in (502, 503, 504):
                            b.fail()
                    allowed = {'content-type','content-encoding','retry-after','cache-control'}
                    headers = [(k.lower(), v) for k,v in upstream.headers.raw if k.decode().lower() in allowed]
                    if 'text/event-stream' in upstream.headers.get('content-type',''):
                        headers = [(k,v) for k,v in headers if k != b'cache-control'] + [(b'cache-control',b'no-cache'),(b'x-accel-buffering',b'no')]
                    started = True
                    await send({'type':'http.response.start','status':upstream.status_code,'headers':headers})
                    async for chunk in upstream.aiter_raw():
                        await send({'type':'http.response.body','body':chunk,'more_body':True})
                    await send({'type':'http.response.body','body':b'','more_body':False})
                    r.completed += 1
            except (httpx.HTTPError, TimeoutError) as exc:
                b.errors += 1
                if isinstance(exc, httpx.TransportError) and not isinstance(exc, httpx.PoolTimeout):
                    b.fail()
                log.warning('backend=%s failure=%s started=%s', b.idx, type(exc).__name__, started)
                if started:
                    raise  # No fabricated DONE, no retry after headers.
                await error(504 if isinstance(exc,(TimeoutError,httpx.TimeoutException)) else 502, 'upstream timeout' if isinstance(exc,(TimeoutError,httpx.TimeoutException)) else 'upstream unavailable')(scope, receive, send)

        async def watch():
            while (await receive())['type'] != 'http.disconnect':
                pass

        tasks = [asyncio.create_task(pump()), asyncio.create_task(watch())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if tasks[0] in done:
                await tasks[0]  # Propagate streaming failure to ASGI server.
            else:
                await tasks[1]
                r.disconnected += 1
        finally:
            try:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if upstream is not None:
                    await upstream.aclose()
            finally:
                b.inflight -= 1


def create_app(router=None):
    r = router or Router()

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=httpx.Timeout(None,connect=5,pool=5,write=15),limits=httpx.Limits(max_connections=r.max_inflight,max_keepalive_connections=r.max_inflight),trust_env=False) as client, httpx.AsyncClient(timeout=r.health_timeout,trust_env=False) as hc:
            r.client, r.health_client = client, hc
            task = asyncio.create_task(r.health_loop())
            try:
                yield
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    app = FastAPI(lifespan=lifespan)
    app.state.router = r

    @app.get('/health')
    @app.get('/ready')
    async def health(request: Request):
        flags = [b.available(r.ttl) for b in r.backends]
        ok = all(flags) if request.url.path == '/ready' else any(flags)
        return JSONResponse({'status':'ok' if all(flags) else 'degraded' if any(flags) else 'unavailable','backends':flags},status_code=200 if ok else 503)

    @app.get('/live')
    async def live():
        return {'status':'ok'}

    @app.get('/v1/models')
    async def models():
        return {'object':'list','data':[{'id':name,'object':'model','created':0,'owned_by':'vllm'} for name in dict.fromkeys([r.model,*r.aliases])]}

    @app.get('/router/stats')
    async def stats():
        return {'version':'v5-candidate','total_inflight':r.total(),'rejected':r.rejected,'completed':r.completed,'disconnected':r.disconnected,'backends':[{'idx':b.idx,'url':b.url,'inflight':b.inflight,'total':b.total,'healthy':b.available(r.ttl),'errors':b.errors,'speculative':b.speculative,'capacity':b.capacity} for b in r.backends]}

    @app.get('/metrics')
    async def metrics():
        lines = [f'router_rejected_total {r.rejected}',f'router_completed_total {r.completed}',f'router_disconnected_total {r.disconnected}',f'router_decision_seconds_total {r.decision_seconds}']
        for b in r.backends:
            for name,val in [('inflight',b.inflight),('routed_total',b.total),('errors_total',b.errors),('healthy',int(b.available(r.ttl)))]:
                lines.append(f'router_backend_{name}{{backend="{b.idx}"}} {val}')
        return Response('\n'.join(lines)+'\n',media_type='text/plain; version=0.0.4')

    @app.post('/v1/chat/completions')
    @app.post('/v1/completions')
    async def proxy(request: Request):
        body = bytearray()
        try:
            async with asyncio.timeout(30):
                async for chunk in request.stream():
                    if len(body) + len(chunk) > r.body_limit:
                        return error(413,'request body too large')
                    body.extend(chunk)
            data = json.loads(body)
        except (ValueError, UnicodeError, RecursionError):
            return error(400,'invalid JSON')
        except TimeoutError:
            return error(400,'request upload timeout')
        if not isinstance(data, dict):
            return error(400,'JSON object required')
        field = 'messages' if request.url.path.endswith('/chat/completions') else 'prompt'
        if field not in data or (field == 'messages' and not isinstance(data[field],list)):
            return error(400,f'{field} required')
        for field in ('max_tokens','max_completion_tokens'):
            val = data.get(field)
            if val is not None and (type(val) is not int or not 1 <= val <= r.output_limit):
                return error(400,f'invalid {field}')
        if r.rewrite:
            data['model'] = r.model
        elif data.get('model') in r.aliases:
            data['model'] = r.model
        elif data.get('model') != r.model:
            return error(400,'unknown model')
        try:
            encoded = json.dumps(data,ensure_ascii=True,allow_nan=False).encode()
            key = affinity_key(data)
        except (ValueError, RecursionError):
            return error(400,'invalid JSON values')
        return ProxiedResponse(r,request.url.path,encoded,key)

    return app


app = create_app()
if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app,host=os.getenv('HOST','127.0.0.1'),port=number('PORT',8000),workers=1,timeout_graceful_shutdown=30,log_level='warning')