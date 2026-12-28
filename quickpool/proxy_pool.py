"""Automatic proxy pool client with per-account distinct-IP sticky assignment.

Supports OpenProxyPool JSON (/api/v1/proxies) and plain-text (/proxies.txt) feeds,
HTTP/HTTPS and SOCKS5 proxies, local cooldown + upstream feedback, and graceful
direct fallback when no healthy proxy is available.
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from urllib.parse import urlencode, urlsplit

import httpx

ALLOWED_PROTOCOLS = ('http', 'https', 'socks5', 'socks5h')
_LINE_SPLIT = re.compile(r'[\r\n,;]+')


class ProxyUnavailable(RuntimeError):
    """Raised only when direct fallback is disabled and no live proxy exists."""


@dataclass(frozen=True)
class ProxyEntry:
    url: str
    protocol: str
    exit_ip: str
    score: float = 50.0
    latency_ms: int = 5000
    raw_url: str = ''


def socks5_supported() -> bool:
    return bool(importlib.util.find_spec('socksio') and importlib.util.find_spec('python_socks'))


def normalize_proxy_url(value: str, default_scheme: str = 'http') -> tuple[str, str] | None:
    raw = (value or '').strip()
    if not raw or raw.startswith('#') or any(ch.isspace() or ord(ch) < 32 for ch in raw):
        return None
    candidate = raw if '://' in raw else f'{default_scheme}://{raw}'
    try:
        parsed = urlsplit(candidate)
        scheme = (parsed.scheme or '').lower()
        if scheme == 'socks5':
            candidate = 'socks5h://' + candidate[len('socks5://'):]
            scheme = 'socks5h'
        if scheme not in ALLOWED_PROTOCOLS:
            return None
        host = parsed.hostname or ''
        port = parsed.port
        if not host or port is None or not (1 <= port <= 65535) or parsed.fragment:
            return None
    except ValueError:
        return None
    proto = 'socks5' if scheme in ('socks5', 'socks5h') else 'http'
    return candidate, proto


def mask_proxy_url(value: str) -> str:
    if not value:
        return ''
    try:
        parsed = urlsplit(value)
        host = f'[{parsed.hostname}]' if parsed.hostname and ':' in parsed.hostname else (parsed.hostname or '')
        port = f':{parsed.port}' if parsed.port else ''
        if parsed.username is not None or parsed.password is not None:
            return f'{parsed.scheme}://***@{host}{port}'
        return f'{parsed.scheme}://{host}{port}'
    except ValueError:
        return '***'


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ('1', 'true', 'yes', 'on')


def _parse_float(value: str | None, default: float, low: float, high: float) -> float:
    try:
        parsed = float(value) if value is not None and value.strip() else default
    except ValueError:
        return default
    return min(high, max(low, parsed))


def _parse_int(value: str | None, default: int, low: int, high: int) -> int:
    try:
        parsed = int(value) if value is not None and value.strip() else default
    except ValueError:
        return default
    return min(high, max(low, parsed))


def _parse_protocols(value: str | None) -> tuple[str, ...]:
    raw = (value or 'http,socks5').strip().lower()
    if raw in ('', 'all'):
        return ('http', 'socks5')
    result = []
    for item in raw.split(','):
        token = item.strip()
        if token in ('http', 'https'):
            token = 'http'
        elif token in ('socks5', 'socks5h'):
            token = 'socks5'
        else:
            continue
        if token not in result:
            result.append(token)
    return tuple(result) or ('http', 'socks5')


def _derive_endpoints(pool_url: str, protocols: tuple[str, ...], target: str, max_latency_ms: int) -> tuple[str, str]:
    raw = pool_url.strip().rstrip('/')
    parsed = urlsplit(raw)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        return '', ''
    origin = f'{parsed.scheme}://{parsed.netloc}'
    path = parsed.path or ''
    if path.endswith(('/proxies.txt', '/api/v1/proxies')):
        fetch_url = raw
        if not parsed.query:
            params: dict[str, str] = {'protocol': ','.join(protocols), 'limit': '0'}
            if target:
                params['target'] = target
            if max_latency_ms > 0:
                params['max_latency'] = str(max_latency_ms)
            fetch_url = raw + '?' + urlencode(params)
        feedback_url = origin + '/api/v1/feedback'
        return fetch_url, feedback_url
    params = {'protocol': ','.join(protocols), 'limit': '0'}
    if target:
        params['target'] = target
    if max_latency_ms > 0:
        params['max_latency'] = str(max_latency_ms)
    base = raw if path else origin
    return f'{base}/api/v1/proxies?{urlencode(params)}', f'{base}/api/v1/feedback'


class ProxyPool:
    """Manages a live proxy catalog and sticky per-account distinct-IP bindings."""

    def __init__(
        self,
        pool_url: str = '',
        *,
        api_key: str = '',
        protocols: tuple[str, ...] = ('http', 'socks5'),
        target: str = '',
        max_latency_ms: int = 0,
        refresh_seconds: float = 60.0,
        cooldown_seconds: float = 300.0,
        allow_direct: bool = True,
        transport=None,
        enable_socks5: bool | None = None,
    ):
        self.pool_url = (pool_url or '').strip()
        self.api_key = (api_key or '').strip()
        self.target = (target or '').strip()
        self.max_latency_ms = max(0, int(max_latency_ms))
        self.refresh_seconds = refresh_seconds
        self.cooldown_seconds = cooldown_seconds
        self.allow_direct = allow_direct
        self.transport = transport
        self._socks5_ok = socks5_supported() if enable_socks5 is None else bool(enable_socks5)
        effective_protocols = tuple(p for p in protocols if p == 'http' or self._socks5_ok) or ('http',)
        self.protocols = effective_protocols
        self.fetch_url, self.feedback_url = (
            _derive_endpoints(self.pool_url, self.protocols, self.target, self.max_latency_ms)
            if self.pool_url else ('', '')
        )
        self._entries: dict[str, ProxyEntry] = {}
        self._assignments: dict[str, str] = {}
        self._cooldown_until: dict[str, float] = {}
        self._refresh_at = 0.0
        self._lock = asyncio.Lock()
        self._refresh_lock = asyncio.Lock()
        self._feedback_tasks: set[asyncio.Task] = set()
        self._closing = False

    @classmethod
    def from_env(cls, *, transport=None) -> ProxyPool:
        return cls(
            os.getenv('QUICKPOOL_PROXY_POOL_URL', ''),
            api_key=os.getenv('QUICKPOOL_PROXY_POOL_KEY', ''),
            protocols=_parse_protocols(os.getenv('QUICKPOOL_PROXY_PROTOCOLS')),
            target=os.getenv('QUICKPOOL_PROXY_TARGET', ''),
            max_latency_ms=_parse_int(os.getenv('QUICKPOOL_PROXY_MAX_LATENCY_MS'), 0, 0, 30000),
            refresh_seconds=_parse_float(os.getenv('QUICKPOOL_PROXY_REFRESH_SECONDS'), 60.0, 10.0, 3600.0),
            cooldown_seconds=_parse_float(os.getenv('QUICKPOOL_PROXY_COOLDOWN_SECONDS'), 300.0, 10.0, 86400.0),
            allow_direct=_parse_bool(os.getenv('QUICKPOOL_PROXY_ALLOW_DIRECT'), True),
            transport=transport,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.fetch_url)

    def _headers(self) -> dict[str, str]:
        return {'Authorization': 'Bearer ' + self.api_key} if self.api_key else {}

    def _parse_payload(self, response: httpx.Response) -> dict[str, ProxyEntry]:
        entries: dict[str, ProxyEntry] = {}
        content_type = (response.headers.get('content-type') or '').lower()
        body = response.text
        if 'json' in content_type or body.lstrip().startswith(('{', '[')):
            try:
                data = response.json()
            except ValueError:
                data = None
            items = data.get('proxies', []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
            for item in items:
                if isinstance(item, str):
                    parsed = normalize_proxy_url(item)
                    if not parsed:
                        continue
                    url, proto = parsed
                    if proto == 'socks5' and not self._socks5_ok:
                        continue
                    host = urlsplit(url).hostname or url
                    entries[url] = ProxyEntry(url=url, protocol=proto, exit_ip=host, raw_url=item.strip())
                elif isinstance(item, dict):
                    raw_url = str(item.get('url') or '').strip()
                    parsed = normalize_proxy_url(raw_url)
                    if not parsed:
                        continue
                    url, proto = parsed
                    if proto == 'socks5' and not self._socks5_ok:
                        continue
                    exit_ip = str(item.get('exit_ip') or urlsplit(url).hostname or url).strip()
                    score = float(item.get('score', 50.0)) if isinstance(item.get('score'), (int, float)) else 50.0
                    latency = int(item.get('latency_ms', 5000)) if isinstance(item.get('latency_ms'), (int, float)) else 5000
                    entries[url] = ProxyEntry(url=url, protocol=proto, exit_ip=exit_ip, score=score,
                                              latency_ms=max(1, latency), raw_url=raw_url)
            return entries

        for line in _LINE_SPLIT.split(body):
            raw_line = line.strip()
            parsed = normalize_proxy_url(raw_line)
            if not parsed:
                continue
            url, proto = parsed
            if proto == 'socks5' and not self._socks5_ok:
                continue
            host = urlsplit(url).hostname or url
            entries[url] = ProxyEntry(url=url, protocol=proto, exit_ip=host, raw_url=raw_line)
        return entries

    async def refresh(self, *, force: bool = False) -> int:
        if not self.enabled or self._closing:
            return 0
        now = time.monotonic()
        if not force and now < self._refresh_at:
            return len(self._entries)
        async with self._refresh_lock:
            now = time.monotonic()
            if not force and now < self._refresh_at:
                return len(self._entries)
            try:
                async with httpx.AsyncClient(transport=self.transport, timeout=5, trust_env=False,
                                             follow_redirects=False) as client:
                    response = await client.get(self.fetch_url, headers=self._headers())
                if response.status_code != 200:
                    self._refresh_at = time.monotonic() + min(15.0, self.refresh_seconds)
                    return len(self._entries)
                fetched = self._parse_payload(response)
            except (httpx.HTTPError, OSError, ValueError, TypeError):
                self._refresh_at = time.monotonic() + min(15.0, self.refresh_seconds)
                return len(self._entries)
            async with self._lock:
                self._entries = fetched
                # Drop expired cooldown entries and dead assignments no longer in catalog.
                cutoff = time.monotonic()
                self._cooldown_until = {k: v for k, v in self._cooldown_until.items() if v > cutoff}
                for aid, url in list(self._assignments.items()):
                    if url not in self._entries:
                        self._assignments.pop(aid, None)
                # Refresh faster when the pool is empty so new nodes are picked up promptly.
                delay = min(15.0, self.refresh_seconds) if not fetched else self.refresh_seconds
                self._refresh_at = cutoff + delay
            return len(fetched)

    async def select(self, account_id: str | None, *, exclude: set[str] | None = None) -> ProxyEntry | None:
        if not self.enabled:
            return None
        await self.refresh()
        excluded = exclude or set()
        async with self._lock:
            now = time.monotonic()
            active = {
                url: entry for url, entry in self._entries.items()
                if url not in excluded and self._cooldown_until.get(url, 0.0) <= now
            }
            if not active:
                if account_id:
                    self._assignments.pop(account_id, None)
                if self.allow_direct:
                    return None
                raise ProxyUnavailable('代理池暂无可用代理')

            other_assignments = {
                aid: url for aid, url in self._assignments.items()
                if aid != account_id and url in active
            }
            ip_counts = Counter(active[url].exit_ip for url in other_assignments.values())
            url_counts = Counter(other_assignments.values())

            if account_id:
                sticky_url = self._assignments.get(account_id)
                if sticky_url in active and ip_counts[active[sticky_url].exit_ip] == 0 and url_counts[sticky_url] == 0:
                    return active[sticky_url]

            # Prefer an unused exit IP first, then minimize IP sharing, ranked by health score and latency.
            ranked = sorted(
                active.values(),
                key=lambda e: (ip_counts[e.exit_ip], url_counts[e.url], -e.score, e.latency_ms, e.url),
            )
            chosen = ranked[0]
            if account_id:
                self._assignments[account_id] = chosen.url
            return chosen

    def _schedule_feedback(self, proxy_url: str, ok: bool, *, latency_ms: int | None = None, reason: str = '') -> None:
        if not self.feedback_url or self._closing:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        entry = self._entries.get(proxy_url)
        feedback_proxy = (entry.raw_url if entry and entry.raw_url else
                          ('socks5://' + proxy_url[len('socks5h://'):] if proxy_url.startswith('socks5h://') else proxy_url))

        async def _send():
            payload = {'proxy': feedback_proxy, 'ok': ok, 'reason': reason[:160]}
            if self.target:
                payload['target'] = self.target
            if latency_ms is not None and latency_ms > 0:
                payload['latency_ms'] = int(latency_ms)
            try:
                async with httpx.AsyncClient(transport=self.transport, timeout=3, trust_env=False,
                                             follow_redirects=False) as client:
                    await client.post(self.feedback_url, json=payload, headers=self._headers())
            except (httpx.HTTPError, OSError, ValueError):
                pass

        task = asyncio.create_task(_send())
        self._feedback_tasks.add(task)
        task.add_done_callback(self._feedback_tasks.discard)

    async def report_success(self, account_id: str | None, proxy_url: str | None, *, latency_ms: int | None = None) -> None:
        if not self.enabled or not proxy_url:
            return
        async with self._lock:
            self._cooldown_until.pop(proxy_url, None)
            if account_id and proxy_url in self._entries:
                self._assignments[account_id] = proxy_url
        self._schedule_feedback(proxy_url, True, latency_ms=latency_ms)

    async def report_failure(self, account_id: str | None, proxy_url: str | None, *,
                             reason: str = '', cooldown: float | None = None) -> None:
        if not self.enabled or not proxy_url:
            return
        duration = self.cooldown_seconds if cooldown is None else max(1.0, float(cooldown))
        async with self._lock:
            self._cooldown_until[proxy_url] = time.monotonic() + duration
            if account_id and self._assignments.get(account_id) == proxy_url:
                self._assignments.pop(account_id, None)
        self._schedule_feedback(proxy_url, False, reason=reason)

    def unbind_account(self, account_id: str) -> None:
        self._assignments.pop(account_id, None)

    def account_proxy_info(self, account_id: str) -> dict | None:
        if not self.enabled:
            return None
        url = self._assignments.get(account_id)
        if not url:
            return None
        entry = self._entries.get(url)
        exit_ip = entry.exit_ip if entry else (urlsplit(url).hostname or '')
        return {'proxy': mask_proxy_url(url), 'exit_ip': exit_ip}

    def status(self) -> dict:
        now = time.monotonic()
        active = {
            url: entry for url, entry in self._entries.items()
            if self._cooldown_until.get(url, 0.0) <= now
        }
        assigned = {aid: url for aid, url in self._assignments.items() if url in active}
        return {
            'enabled': self.enabled,
            'alive': len(active),
            'total_cached': len(self._entries),
            'unique_exit_ips': len({e.exit_ip for e in active.values()}),
            'assigned_accounts': len(assigned),
            'assigned_unique_ips': len({active[u].exit_ip for u in assigned.values()}),
            'allow_direct': self.allow_direct,
            'socks5_supported': self._socks5_ok,
        }

    async def close(self) -> None:
        self._closing = True
        if self._feedback_tasks:
            for task in list(self._feedback_tasks):
                task.cancel()
            await asyncio.gather(*tuple(self._feedback_tasks), return_exceptions=True)
            self._feedback_tasks.clear()
