import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi.testclient import TestClient
from websockets.exceptions import InvalidStatus, ProxyError
from websockets.http11 import Response as WsResponse

from quickpool.main import create_app
from quickpool.models import AccountCreate
from quickpool.native_auth import NativeAuth
from quickpool.proxy_pool import ProxyPool, ProxyUnavailable, mask_proxy_url, normalize_proxy_url
from quickpool.store import Store

from .test_gateway import NativeSocket, credentials


def _mock_pool_transport(proxies, feedback_log=None, *, fail_fetch=False, plain_text=False):
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == '/api/v1/feedback':
            if feedback_log is not None:
                feedback_log.append(json.loads(request.content.decode()))
            return httpx.Response(200, json={'ok': True})
        if fail_fetch:
            return httpx.Response(503, json={'error': 'down'})
        if plain_text or request.url.path.endswith('/proxies.txt'):
            lines = '\n'.join(p['url'] if isinstance(p, dict) else p for p in proxies)
            return httpx.Response(200, text=lines, headers={'content-type': 'text/plain'})
        return httpx.Response(200, json={'count': len(proxies), 'proxies': proxies})

    return httpx.MockTransport(handler)


def test_normalize_and_mask_proxy_url():
    assert normalize_proxy_url('http://198.51.100.10:8080') == ('http://198.51.100.10:8080', 'http')
    assert normalize_proxy_url('198.51.100.10:8080') == ('http://198.51.100.10:8080', 'http')
    assert normalize_proxy_url('socks5://198.51.100.11:1080') == ('socks5h://198.51.100.11:1080', 'socks5')
    assert normalize_proxy_url('socks5h://user:secret@198.51.100.12:1080') == (
        'socks5h://user:secret@198.51.100.12:1080', 'socks5'
    )
    assert normalize_proxy_url('socks4://198.51.100.13:1080') is None
    assert normalize_proxy_url('ftp://198.51.100.14:21') is None
    assert normalize_proxy_url('# comment') is None
    assert normalize_proxy_url('http://198.51.100.10:99999') is None

    assert mask_proxy_url('http://user:secret@198.51.100.10:8080') == 'http://***@198.51.100.10:8080'
    assert mask_proxy_url('socks5h://198.51.100.11:1080') == 'socks5h://198.51.100.11:1080'


def test_distinct_ip_sticky_assignment_and_sharing_balance():
    proxies = [
        {'url': 'http://198.51.100.1:8080', 'exit_ip': '203.0.113.1', 'score': 95, 'latency_ms': 120},
        {'url': 'http://198.51.100.2:8080', 'exit_ip': '203.0.113.1', 'score': 90, 'latency_ms': 140},
        {'url': 'socks5://198.51.100.3:1080', 'exit_ip': '203.0.113.2', 'score': 80, 'latency_ms': 200},
        {'url': 'http://198.51.100.4:8080', 'exit_ip': '203.0.113.3', 'score': 70, 'latency_ms': 250},
    ]

    async def scenario():
        pool = ProxyPool('http://proxy.local:8080', transport=_mock_pool_transport(proxies), enable_socks5=True)
        try:
            a = await pool.select('acc-a')
            b = await pool.select('acc-b')
            c = await pool.select('acc-c')
            assert a and b and c
            # Three accounts must receive three distinct exit IPs (skipping the duplicate exit_ip on 198.51.100.2).
            assert len({a.exit_ip, b.exit_ip, c.exit_ip}) == 3
            assert b.url == 'socks5h://198.51.100.3:1080'
            # Repeated selects stay sticky to each account's assigned proxy.
            assert (await pool.select('acc-a')).url == a.url
            assert (await pool.select('acc-b')).url == b.url
            assert (await pool.select('acc-c')).url == c.url
            # A fourth account exceeds unique exit IPs (3), so it picks the least-shared exit IP + unused proxy URL.
            d = await pool.select('acc-d')
            assert d and d.url == 'http://198.51.100.2:8080'
            status = pool.status()
            assert status['enabled'] is True
            assert status['alive'] == 4
            assert status['unique_exit_ips'] == 3
            assert status['assigned_accounts'] == 4
            assert status['assigned_unique_ips'] == 3
        finally:
            await pool.close()

    asyncio.run(scenario())


def test_socks5_filtered_when_disabled_and_plain_text_feed():
    proxies = [
        'socks5://198.51.100.10:1080',
        'http://198.51.100.11:8080',
        'socks4://198.51.100.12:1080',
    ]

    async def scenario():
        pool = ProxyPool('http://proxy.local:8080/proxies.txt',
                         transport=_mock_pool_transport(proxies, plain_text=True), enable_socks5=False)
        try:
            lease = await pool.select('acc-1')
            assert lease and lease.url == 'http://198.51.100.11:8080'
            assert pool.status()['alive'] == 1
            assert pool.status()['socks5_supported'] is False
        finally:
            await pool.close()

    asyncio.run(scenario())


def test_failure_cooldown_feedback_and_direct_fallback():
    feedback = []
    proxies = [
        {'url': 'socks5://198.51.100.20:1080', 'exit_ip': '203.0.113.20', 'score': 90, 'latency_ms': 100},
        {'url': 'http://198.51.100.21:8080', 'exit_ip': '203.0.113.21', 'score': 80, 'latency_ms': 150},
    ]

    async def scenario():
        pool = ProxyPool('http://proxy.local:8080',
                         transport=_mock_pool_transport(proxies, feedback),
                         allow_direct=True, enable_socks5=True)
        try:
            first = await pool.select('acc-1')
            assert first and first.url == 'socks5h://198.51.100.20:1080'
            await pool.report_failure('acc-1', first.url, reason='ProxyError', cooldown=120)
            second = await pool.select('acc-1')
            assert second and second.url == 'http://198.51.100.21:8080'
            await pool.report_failure('acc-1', second.url, reason='ConnectTimeout', cooldown=120)
            # All proxies are in cooldown -> graceful direct fallback returns None.
            assert await pool.select('acc-1') is None
            await asyncio.sleep(0.05)
            # Feedback preserves the raw socks5:// URL OpenProxyPool expects.
            assert any(item['proxy'] == 'socks5://198.51.100.20:1080' and item['ok'] is False for item in feedback)
        finally:
            await pool.close()

        strict = ProxyPool('http://proxy.local:8080',
                           transport=_mock_pool_transport([], fail_fetch=True),
                           allow_direct=False, enable_socks5=True)
        try:
            with pytest.raises(ProxyUnavailable):
                await strict.select('acc-1')
        finally:
            await strict.close()

    asyncio.run(scenario())


def test_gateway_assigns_distinct_proxies_and_fails_over_broken_proxy(tmp_path):
    proxies = [
        {'url': 'http://user:pass@198.51.100.30:8080', 'exit_ip': '203.0.113.30', 'score': 95, 'latency_ms': 100},
        {'url': 'socks5://198.51.100.31:1080', 'exit_ip': '203.0.113.31', 'score': 90, 'latency_ms': 120},
        {'url': 'http://198.51.100.32:8080', 'exit_ip': '203.0.113.32', 'score': 85, 'latency_ms': 140},
    ]
    feedback = []
    proxy_pool = ProxyPool('http://proxy.local:8080',
                           transport=_mock_pool_transport(proxies, feedback),
                           allow_direct=True, enable_socks5=True)

    seen_calls = []

    async def handle_http(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={'cellHost': 'cell.quick.aws.com'})

    @asynccontextmanager
    async def ws_connect(url, **kwargs):
        proxy = kwargs['proxy']
        tenant = kwargs['additional_headers']['Authorization'].removeprefix('Bearer PRIVATE_ACCESS_')
        seen_calls.append((tenant, proxy))
        # Simulate broken proxy #1 raising ProxyError and proxy #2 returning AWS WAF 403 on first try.
        if proxy == 'http://user:pass@198.51.100.30:8080':
            raise ProxyError('proxy tunnel refused')
        if tenant == 'a' and proxy == 'socks5h://198.51.100.31:1080':
            raise InvalidStatus(WsResponse(403, 'Forbidden', headers=[]))
        yield NativeSocket({'reply': f'ok-from-{tenant}'})

    app = create_app(tmp_path, transport=httpx.MockTransport(handle_http),
                     ws_connect=ws_connect, proxy_pool=proxy_pool)
    with TestClient(app) as client:
        store = app.state.store
        admin = {'Authorization': 'Bearer ' + store.admin_key}
        api = {'Authorization': 'Bearer ' + store.reveal_api_key('default')}
        acc_a = store.create_account(AccountCreate(name='A', weight=1))['id']
        acc_b = store.create_account(AccountCreate(name='B', weight=1))['id']
        store.set_credentials(acc_a, credentials('a'), state='ready')
        store.set_credentials(acc_b, credentials('b'), state='ready')

        # Request 1 uses account A: proxy 30 fails (ProxyError), proxy 31 fails (403 WAF), proxy 32 succeeds!
        r1 = client.post('/v1/chat/completions', headers=api,
                         json={'model': 'amazon-smart', 'messages': [{'role': 'user', 'content': 'hi'}]})
        assert r1.status_code == 200
        assert r1.json()['choices'][0]['message']['content'] == 'ok-from-a'
        # Account A must remain healthy (ready, 0 failures) because proxy failover absorbed the bad proxies.
        assert store.account(acc_a)['state'] == 'ready'
        assert store.account(acc_a)['failures'] == 0

        # Request 2 uses account B: proxy 30 & 31 are in cooldown, so it falls back or uses available live proxy.
        r2 = client.post('/v1/chat/completions', headers=api,
                         json={'model': 'amazon-smart', 'messages': [{'role': 'user', 'content': 'hi2'}]})
        assert r2.status_code == 200
        assert r2.json()['choices'][0]['message']['content'] == 'ok-from-b'

        overview = client.get('/api/overview', headers=admin).json()
        assert overview['proxy_pool']['enabled'] is True
        by_id = {a['id']: a for a in overview['accounts']}
        assert by_id[acc_a]['proxy'] == {'proxy': 'http://198.51.100.32:8080', 'exit_ip': '203.0.113.32'}
        # Credentials in proxy URLs must never leak in overview responses.
        assert 'user:pass' not in json.dumps(overview)


def test_gateway_two_accounts_use_two_distinct_exit_ips(tmp_path):
    proxies = [
        {'url': 'http://198.51.100.50:8080', 'exit_ip': '203.0.113.50', 'score': 95, 'latency_ms': 100},
        {'url': 'socks5://198.51.100.51:1080', 'exit_ip': '203.0.113.51', 'score': 90, 'latency_ms': 120},
    ]
    proxy_pool = ProxyPool('http://proxy.local:8080',
                           transport=_mock_pool_transport(proxies),
                           allow_direct=True, enable_socks5=True)
    seen = {}

    async def handle_http(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={'cellHost': 'cell.quick.aws.com'})

    @asynccontextmanager
    async def ws_connect(url, **kwargs):
        tenant = kwargs['additional_headers']['Authorization'].removeprefix('Bearer PRIVATE_ACCESS_')
        seen.setdefault(tenant, []).append(kwargs['proxy'])
        yield NativeSocket({'reply': f'ok-{tenant}'})

    app = create_app(tmp_path, transport=httpx.MockTransport(handle_http),
                     ws_connect=ws_connect, proxy_pool=proxy_pool)
    with TestClient(app) as client:
        store = app.state.store
        api = {'Authorization': 'Bearer ' + store.reveal_api_key('default')}
        acc_a = store.create_account(AccountCreate(name='A', weight=1))['id']
        acc_b = store.create_account(AccountCreate(name='B', weight=1))['id']
        store.set_credentials(acc_a, credentials('a'), state='ready')
        store.set_credentials(acc_b, credentials('b'), state='ready')

        for i in range(4):
            r = client.post('/v1/chat/completions', headers=api,
                            json={'model': 'amazon-smart', 'messages': [{'role': 'user', 'content': f'hi-{i}'}]})
            assert r.status_code == 200

        assert set(seen['a']) == {'http://198.51.100.50:8080'}
        assert set(seen['b']) == {'socks5h://198.51.100.51:1080'}
        assert app.state.proxy_pool.status()['assigned_unique_ips'] == 2


def test_native_auth_token_post_retries_connect_error_but_not_read_timeout(tmp_path, monkeypatch):
    proxies = [
        {'url': 'http://198.51.100.40:8080', 'exit_ip': '203.0.113.40', 'score': 90, 'latency_ms': 100},
        {'url': 'http://198.51.100.41:8080', 'exit_ip': '203.0.113.41', 'score': 80, 'latency_ms': 120},
    ]

    async def scenario():
        store = Store(tmp_path)
        pool = ProxyPool('http://proxy.local:8080', transport=_mock_pool_transport(proxies), allow_direct=True)
        auth = NativeAuth(store, port=0, proxy_pool=pool)
        attempts = []
        mode = {'kind': 'connect'}

        class FakeClient:
            def __init__(self, proxy):
                self.proxy = proxy

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, url, **kwargs):
                attempts.append(self.proxy)
                if mode['kind'] == 'connect' and len(attempts) == 1:
                    raise httpx.ConnectError('proxy unreachable')
                if mode['kind'] == 'read_timeout':
                    raise httpx.ReadTimeout('upstream read timeout after request sent')
                return httpx.Response(200, json={'access_token': 'new-at', 'refresh_token': 'new-rt', 'expires_in': 3600})

        monkeypatch.setattr(auth, 'client', lambda *, proxy=None: FakeClient(proxy))
        try:
            # ConnectError before sending request safely fails over to proxy #2.
            resp = await auth._post('https://oidc.us-east-1.amazonaws.com/token',
                                    account_id='acc-1', safe_retry_on_read_error=False, data={})
            assert resp.status_code == 200
            assert attempts == ['http://198.51.100.40:8080', 'http://198.51.100.41:8080']

            # ReadTimeout on /token MUST NOT retry to protect rotating refresh_tokens.
            attempts.clear()
            mode['kind'] = 'read_timeout'
            with pytest.raises(httpx.ReadTimeout):
                await auth._post('https://oidc.us-east-1.amazonaws.com/token',
                                 account_id='acc-1', safe_retry_on_read_error=False, data={})
            assert attempts == ['http://198.51.100.41:8080']
        finally:
            await auth.close()
            await pool.close()
            store.close()

    asyncio.run(scenario())
