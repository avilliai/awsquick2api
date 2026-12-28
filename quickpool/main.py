from __future__ import annotations

import asyncio
import hmac
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .cli_api import register_cli_routes
from .compat import CompatibilityError, Prepared, UpstreamRefusalError
from .models import (
    DEFAULT_MODEL,
    MODEL_IDS,
    AccountCreate,
    AccountPatch,
    ChatRequest,
    NativeCallbackRequest,
    NativeLoginRequest,
    model_options,
)
from .native_auth import AuthError, NativeAuth
from .native_upstream import Upstream, UpstreamError
from .pool import Pool, PoolUnavailable
from .proxy_pool import ProxyPool
from .quota import Quotas
from .store import Store
from .transfer import TransferError, export_accounts, import_accounts


class TransferRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    passphrase: str = Field(min_length=12,max_length=1024,repr=False)
    account_ids: list[str] | None = None
    bundle: dict | None = None


class ApiKeyCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80)


def create_app(data_dir: Path | None = None, transport=None, ws_connect=None, proxy_pool: ProxyPool | None = None):
    @asynccontextmanager
    async def lifespan(app):
        store = Store(data_dir or Path(os.getenv("QUICKPOOL_DATA_DIR", "data")))
        proxies = proxy_pool if proxy_pool is not None else ProxyPool.from_env()
        auth = NativeAuth(store, port=int(os.getenv("QUICKPOOL_CALLBACK_PORT", "18080")),
                          transport=transport, proxy_pool=proxies)
        app.state.store, app.state.auth, app.state.proxy_pool = store, auth, proxies
        app.state.pool = Pool(store)
        app.state.upstream = Upstream(store, auth, connect=ws_connect, transport=transport, proxy_pool=proxies)
        app.state.quotas = Quotas(auth, transport, proxy_pool=proxies)
        auth.start()
        if proxies.enabled:
            await proxies.refresh(force=True)
        print(f"QuickPool {__version__} | Admin key: {store.directory / 'admin.key'}", flush=True)
        try:
            yield
        finally:
            await auth.close()
            await proxies.close()
            store.close()

    app = FastAPI(title="QuickPool · Amazon Quick Gateway", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def limits_and_headers(request: Request, call_next):
        # Bound both Content-Length and streamed/chunked request bodies.
        limit = 5 * 1024 * 1024
        total = 0
        chunks = []
        async for chunk in request.stream():
            total += len(chunk)
            if total > limit:
                return JSONResponse({"error": {"message": "请求体超过 5 MiB", "type": "invalid_request_error"}}, 413)
            chunks.append(chunk)
        request._body = b"".join(chunks)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Pydantic's default details can echo credentials or the complete request.
        errors = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"error": {"message": "请求参数无效", "type": "invalid_request_error",
                                       "details": errors}}, 422)

    def admin(request: Request):
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if not hmac.compare_digest(token.encode(), request.app.state.store.admin_key.encode()):
            raise HTTPException(401, "管理密钥无效")

    def api_access(request: Request):
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if request.url.path in ('/messages', '/v1/messages', '/messages/count_tokens', '/v1/messages/count_tokens'):
            token = token or request.headers.get('x-api-key', '')
        store = request.app.state.store
        if not store.authenticate_api_key(token):
            raise HTTPException(401, "API 密钥无效")

    def get_account(account_id):
        account = app.state.store.account(account_id)
        if not account:
            raise HTTPException(404, "账号不存在")
        return account

    @app.get("/healthz")
    async def health():
        return {"status": "ok", "version": __version__}

    @app.get("/api/overview", dependencies=[Depends(admin)])
    async def overview():
        accounts = app.state.store.accounts()
        for account in accounts:
            account["inflight"] = app.state.pool.inflight[account["id"]]
            account['quota'] = app.state.quotas.cached(account['id'])
            account['proxy'] = app.state.proxy_pool.account_proxy_info(account['id'])
        return {"accounts": accounts, "stats": app.state.store.stats(), "version": __version__,
                "auth_mode": "desktop-oauth", "proxy_pool": app.state.proxy_pool.status()}

    @app.get("/api/config", dependencies=[Depends(admin)])
    async def config():
        return {"api_key_masked": 'sk-quick-••••••••', "model": DEFAULT_MODEL, "models": list(MODEL_IDS), "version": __version__,
                "strategy": "weighted-least-connections", "max_attempts": 3}

    @app.post('/api/config/reveal-key', dependencies=[Depends(admin)])
    async def reveal_key():
        value = app.state.store.reveal_api_key('default')
        if value is None:
            raise HTTPException(404, '默认密钥已撤销，请在 API 接入页面创建新密钥')
        return {'api_key': value}

    @app.get('/api/keys', dependencies=[Depends(admin)])
    async def list_api_keys():
        return {'keys': app.state.store.api_keys()}

    @app.post('/api/keys', dependencies=[Depends(admin)], status_code=201)
    async def create_api_key(value: ApiKeyCreate):
        try:
            return app.state.store.create_api_key(value.name)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post('/api/keys/{key_id}/reveal', dependencies=[Depends(admin)])
    async def reveal_api_key(key_id: str):
        value = app.state.store.reveal_api_key(key_id)
        if value is None:
            raise HTTPException(404, '密钥不存在或已撤销')
        return {'api_key': value}

    @app.delete('/api/keys/{key_id}', dependencies=[Depends(admin)], status_code=204)
    async def revoke_api_key(key_id: str):
        if not app.state.store.revoke_api_key(key_id):
            raise HTTPException(404, '密钥不存在')

    @app.post("/api/accounts", dependencies=[Depends(admin)], status_code=201)
    async def add_account(account: AccountCreate):
        if len(app.state.store.accounts()) >= 100:
            raise HTTPException(409, "账号数已达到 100 个")
        return app.state.store.create_account(account)

    @app.exception_handler(TransferError)
    async def transfer_error(request,exc):
        return JSONResponse({'detail':str(exc)},400)

    @app.post('/api/accounts/export', dependencies=[Depends(admin)])
    async def account_export(value: TransferRequest):
        if any(app.state.pool.inflight.values()):
            raise HTTPException(409,'请等待账号池中的请求结束再导出')
        return export_accounts(app.state.store,value.passphrase,value.account_ids)

    @app.post('/api/accounts/import', dependencies=[Depends(admin)])
    async def account_import(value: TransferRequest):
        return import_accounts(app.state.store,value.bundle or {},value.passphrase)

    @app.patch("/api/accounts/{account_id}", dependencies=[Depends(admin)])
    async def patch_account(account_id: str, patch: AccountPatch):
        get_account(account_id)
        values = patch.model_dump(exclude_none=True)
        return app.state.store.patch_account(account_id, values)

    @app.delete("/api/accounts/{account_id}", dependencies=[Depends(admin)], status_code=204)
    async def remove_account(account_id: str):
        get_account(account_id)
        if app.state.pool.inflight[account_id]:
            raise HTTPException(409, "账号仍有运行中的请求")
        app.state.auth.cancel(account_id)
        app.state.proxy_pool.unbind_account(account_id)
        app.state.store.delete_account(account_id)

    @app.exception_handler(AuthError)
    async def auth_error(request, exc):
        return JSONResponse({"detail": str(exc)}, exc.status)

    @app.post("/api/accounts/{account_id}/login", dependencies=[Depends(admin)])
    async def login(account_id: str, value: NativeLoginRequest | None = None):
        value = value or NativeLoginRequest()
        get_account(account_id)
        if app.state.pool.inflight[account_id]:
            raise HTTPException(409, "请等待当前账号请求结束")
        return await app.state.auth.begin(account_id, value.provider, value.region)

    @app.post("/api/accounts/{account_id}/auth/callback", dependencies=[Depends(admin)])
    async def auth_callback(account_id: str, value: NativeCallbackRequest):
        get_account(account_id)
        if app.state.pool.inflight[account_id]:
            raise HTTPException(409, "请等待当前账号请求结束")
        return await app.state.auth.submit_callback(account_id, value.callback_url)

    @app.get("/api/accounts/{account_id}/auth/status", dependencies=[Depends(admin)])
    async def auth_status(account_id: str):
        get_account(account_id)
        return app.state.auth.status(account_id)

    @app.post('/api/accounts/{account_id}/quota/refresh', dependencies=[Depends(admin)])
    async def refresh_quota(account_id: str):
        get_account(account_id)
        return await app.state.quotas.refresh(account_id)

    @app.get("/api/accounts/{account_id}/auth/events", dependencies=[Depends(admin)])
    async def auth_events(account_id: str):
        get_account(account_id)
        return {"events": app.state.store.auth_events(account_id)}

    @app.post("/api/accounts/{account_id}/auth/cancel", dependencies=[Depends(admin)])
    async def auth_cancel(account_id: str):
        get_account(account_id)
        app.state.auth.cancel(account_id)
        return {"cancelled": True}

    @app.post("/api/accounts/{account_id}/auth/refresh", dependencies=[Depends(admin)])
    async def auth_refresh(account_id: str):
        get_account(account_id)
        await app.state.auth.credentials(account_id, force=True)
        return app.state.auth.status(account_id)

    @app.api_route("/api/accounts/{account_id}/template", methods=["GET", "PUT"], dependencies=[Depends(admin)])
    @app.post("/api/accounts/{account_id}/har", dependencies=[Depends(admin)])
    async def removed_browser_auth(account_id: str):
        get_account(account_id)
        raise HTTPException(410, "网页请求模板已停用，请使用桌面原生授权")

    @app.post("/api/accounts/{account_id}/test", dependencies=[Depends(admin)])
    async def test_account(account_id: str):
        account = get_account(account_id)
        async with app.state.pool.lock:
            if app.state.pool.inflight[account_id]:
                raise HTTPException(409, "请等待运行中的请求结束")
            app.state.pool.inflight[account_id] += 1
        start = time.monotonic()
        status, message, chars, retry_after = 200, "", 0, 60
        output = []
        request_id = "test-" + uuid.uuid4().hex
        try:
            async for delta in app.state.upstream.stream(account, [{"role": "user", "content": "仅回复 OK"}]):
                chars += len(delta)
                output.append(delta)
            return {"ok": True, "output": "".join(output)[:2000], "duration_ms": round((time.monotonic() - start) * 1000), "output_chars": chars}
        except UpstreamError as exc:
            status, message, retry_after = exc.status, str(exc), exc.retry_after
            raise HTTPException(502, message) from exc
        except asyncio.CancelledError:
            status = 499
            raise
        finally:
            await app.state.pool.release(account_id, status, retry_after, message)
            app.state.store.log(request_id, account_id, status, round((time.monotonic() - start) * 1000), chars, message)

    @app.get("/api/logs", dependencies=[Depends(admin)])
    async def logs():
        return {"requests": app.state.store.logs()}

    @app.get("/v1/models", dependencies=[Depends(api_access)])
    async def models():
        return {"object": "list", "data": [{"id": name, "object": "model", "created": 0,
                    "owned_by": "amazon", "agent_mode": model_options(name)[0],
                    "thinking_effort": model_options(name)[1],
                    "thinking_support": 'desktop-normalizes-to-off' if model_options(name)[0] == 'fast' else 'optional'}
                    for name in MODEL_IDS]}

    @app.post("/v1/chat/completions", dependencies=[Depends(api_access)])
    async def completions(value: ChatRequest):
        request_id = "chatcmpl-" + uuid.uuid4().hex
        started = time.monotonic()
        created = int(time.time())
        try:
            prepared = Prepared(value)
        except CompatibilityError as exc:
            return JSONResponse({'error':{'message':str(exc),'type':'invalid_request_error'}},400)

        def chunk(delta, finish=None):
            return {"id": request_id, "object": "chat.completion.chunk", "created": created,
                    "model": value.model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        def sse_encode(event):
            return "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"

        def complete_response(message, finish, *, adapter_header=False):
            if value.stream:
                async def buffered_sse():
                    delta = {k: v for k, v in message.items() if k != "role"}
                    if "tool_calls" in delta:
                        delta["tool_calls"] = [dict(call, index=i) for i, call in enumerate(delta["tool_calls"])]
                    for event in (chunk({"role": "assistant"}), chunk(delta), chunk({}, finish)):
                        yield sse_encode(event)
                    yield "data: [DONE]\n\n"
                headers = {"X-Accel-Buffering": "no", "X-Request-ID": request_id}
                if adapter_header:
                    headers["X-QuickPool-Adapter"] = "buffered-json"
                return StreamingResponse(buffered_sse(), media_type="text/event-stream", headers=headers)
            return {"id": request_id, "object": "chat.completion", "created": created, "model": value.model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}]}

        messages = [{'role':'user','content':prepared.prompt}]
        refusal_peek_chars = 240
        max_refusal_retries = 1
        tried = set()
        transport_attempts = 0
        refusal_attempts = 0
        last_error = None
        last_refusal = None
        account = None
        iterator = None
        first = ""
        while transport_attempts < 3:
            try:
                account = await app.state.pool.acquire(tried)
            except PoolUnavailable:
                break
            iterator = app.state.upstream.stream(account, messages, agent_mode=value.mode,
                                                 thinking_effort=value.effort, images=prepared.images)
            parts = []
            try:
                if prepared.buffered or (prepared.guard_refusals and not value.stream):
                    async for delta in iterator:
                        parts.append(delta)
                    full_text = "".join(parts)
                    if prepared.buffered:
                        message, finish = prepared.result(full_text)
                    else:
                        prepared.check_refusal(full_text)
                        message, finish = {"role": "assistant", "content": full_text}, "stop"
                    await iterator.aclose()
                    await app.state.pool.release(account["id"], 200, 60, "")
                    app.state.store.log(request_id, account["id"], 200,
                                        round((time.monotonic() - started) * 1000), len(full_text), "",
                                        model=value.model)
                    return complete_response(message, finish, adapter_header=prepared.buffered)

                if prepared.guard_refusals and value.stream:
                    peek_chars = 0
                    stream_done = False
                    while peek_chars < refusal_peek_chars:
                        delta = await anext(iterator, None)
                        if delta is None:
                            stream_done = True
                            break
                        parts.append(delta)
                        peek_chars += len(delta)
                        prepared.check_refusal("".join(parts))
                    if not parts:
                        raise UpstreamError(502, "Quick 原生流已结束，但没有文本回复")
                    peek_text = "".join(parts)
                    prepared.check_refusal(peek_text)
                    if stream_done:
                        await iterator.aclose()
                        await app.state.pool.release(account["id"], 200, 60, "")
                        app.state.store.log(request_id, account["id"], 200,
                                            round((time.monotonic() - started) * 1000), len(peek_text), "",
                                            model=value.model)
                        return complete_response({"role": "assistant", "content": peek_text}, "stop")
                    first = peek_text
                    break

                first = await anext(iterator)
                break
            except UpstreamRefusalError as exc:
                last_refusal = exc
                chars = sum(len(p) for p in parts)
                await iterator.aclose()
                await app.state.pool.release(account["id"], 422, 60, str(exc))
                is_final = refusal_attempts >= max_refusal_retries
                app.state.store.log(request_id if is_final else uuid.uuid4().hex, account["id"], 502,
                                    round((time.monotonic() - started) * 1000), chars, str(exc),
                                    model=value.model)
                refusal_attempts += 1
                if not is_final:
                    account = None
                    iterator = None
                    continue
                return JSONResponse({"error": {"message": str(exc), "type": "upstream_error",
                                               "code": "upstream_refusal"}}, 502)
            except CompatibilityError as exc:
                chars = sum(len(p) for p in parts)
                await iterator.aclose()
                await app.state.pool.release(account["id"], 422, 60, str(exc))
                app.state.store.log(request_id, account["id"], 502,
                                    round((time.monotonic() - started) * 1000), chars, str(exc),
                                    model=value.model)
                return JSONResponse({"error": {"message": str(exc), "type": "upstream_error"}}, 502)
            except UpstreamError as exc:
                last_error = exc
                chars = sum(len(p) for p in parts)
                await iterator.aclose()
                await app.state.pool.release(account["id"], exc.status, exc.retry_after, str(exc))
                app.state.store.log(request_id if chars else uuid.uuid4().hex, account["id"], exc.status,
                                    round((time.monotonic() - started) * 1000), chars, str(exc),
                                    model=value.model)
                if chars:
                    return JSONResponse({"error": {"message": str(exc), "type": "upstream_error"}}, 502)
                tried.add(account["id"])
                transport_attempts += 1
                account = None
                iterator = None
                if exc.status not in (401, 403, 429, 502, 503, 504) and exc.status < 500:
                    break
            except BaseException:
                await iterator.aclose()
                await app.state.pool.release(account["id"], 499)
                raise
        if not first or account is None or iterator is None:
            if last_refusal and not last_error:
                return JSONResponse({"error": {"message": str(last_refusal), "type": "upstream_error",
                                               "code": "upstream_refusal"}}, 502)
            message = str(last_error) if last_error else "没有可用账号：请先添加并授权账号，或等待冷却结束"
            if last_error and last_error.status == 400:
                return JSONResponse({'error':{'message':message,'type':'invalid_request_error'}},400)
            return JSONResponse({"error": {"message": message, "type": "upstream_unavailable",
                                           "code": "no_available_account"}}, 503, headers={"Retry-After": "10"})

        async def output():
            status, pool_status, error, chars, retry_after = 200, 200, "", 0, 60
            try:
                chars += len(first)
                yield first
                async for delta in iterator:
                    chars += len(delta)
                    yield delta
            except UpstreamError as exc:
                status = pool_status = exc.status
                error, retry_after = str(exc), exc.retry_after
                raise
            except (asyncio.CancelledError, GeneratorExit):
                status = pool_status = 499
                raise
            finally:
                await iterator.aclose()
                await app.state.pool.release(account["id"], pool_status, retry_after, error)
                app.state.store.log(request_id, account["id"], status,
                                    round((time.monotonic() - started) * 1000), chars, error, model=value.model)

        if value.stream:
            async def sse():
                generator = output()
                try:
                    # Start the owning generator before the first network yield so
                    # disconnects immediately after the role frame still release the lease.
                    initial = await anext(generator)
                    yield sse_encode(chunk({"role": "assistant"}))
                    yield sse_encode(chunk({"content": initial}))
                    async for text in generator:
                        yield sse_encode(chunk({"content": text}))
                    yield sse_encode(chunk({}, "stop"))
                    yield "data: [DONE]\n\n"
                except UpstreamError as exc:
                    # Never switch account after sending text: avoid duplicate/cross-account responses.
                    yield sse_encode({"error": {"message": str(exc), "type": "upstream_error", "code": exc.status}})
                finally:
                    await generator.aclose()
            return StreamingResponse(sse(), media_type="text/event-stream",
                                     headers={"X-Accel-Buffering": "no", "X-Request-ID": request_id})

        try:
            text = "".join([delta async for delta in output()])
        except UpstreamError as exc:
            return JSONResponse({"error": {"message": str(exc), "type": "upstream_error"}}, 502)
        return {"id": request_id, "object": "chat.completion", "created": created, "model": value.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}]}

    register_cli_routes(app, completions, api_access)

    static = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/")
    async def index():
        return FileResponse(static / "index.html")

    return app

