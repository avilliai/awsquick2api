"""Version-bound desktop usage summary. Units are service credits, never tokens."""
from __future__ import annotations

import math
import time

import httpx

from .native_auth import AuthError, trusted_url
from .proxy_pool import ProxyUnavailable


def normalize_usage(summary):
    if not isinstance(summary,dict):
        return {'status':'unavailable','reason':'上游未提供额度数据','updated_at':time.time()}
    result = {'status':'available','updated_at':time.time(),'unit':'agent_minutes'}
    for period in ('monthly','session'):
        source = summary.get(period+'Usage')
        if not isinstance(source,dict):
            source = {key:summary.get(period+key[0].upper()+key[1:]) for key in (
                'usedPercentage','resetsAt','resumeInMinutes','availableUnits','provisionedUnits',
                'provisionedUnitsWithoutOverage','overageUnits')}
        values = {}
        for key in ('usedPercentage','availableUnits','provisionedUnits','provisionedUnitsWithoutOverage',
                    'overageUnits','resumeInMinutes'):
            value = source.get(key)
            if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value >= 0:
                values[key] = value
        reset = source.get('resetsAt')
        if isinstance(reset,(str,int,float)) and len(str(reset)) <= 80:
            values['resetsAt'] = reset
        if values:
            result[period] = values
    if not any(period in result for period in ('monthly','session')):
        result.update(status='unavailable',reason='上游未提供额度数据')
    return result


def gateway_usage(data):
    entitlement = next((e for e in data.get('entitlements',[]) if isinstance(e,dict)
                        and e.get('unitType')=='AUTOMATION_AGENT_HOUR_UNIT'),{})
    available, provisioned = entitlement.get('numMinsAvailable'),entitlement.get('numMinsProvisioned')
    monthly = {'availableUnits':available,'provisionedUnits':provisioned,
               'overageUnits':entitlement.get('numMinsOverage')}
    if (isinstance(available,(int,float)) and isinstance(provisioned,(int,float)) and provisioned>0):
        monthly['usedPercentage'] = max(0,(provisioned-available)/provisioned*100)
    rate = entitlement.get('rateLimitStatus') or {}
    return {'monthlyUsage':monthly,'sessionUsage':{'usedPercentage':rate.get('consumptionPercentage'),
                                                 'resumeInMinutes':rate.get('estimatedMinutesToResume')}}


class Quotas:
    def __init__(self, auth, transport=None, proxy_pool=None):
        self.auth, self.transport, self.proxy_pool, self.cache = auth, transport, proxy_pool, {}

    def _client(self, proxy: str | None = None) -> httpx.AsyncClient:
        timeout = httpx.Timeout(10.0, connect=6.0) if proxy else 10
        kwargs = {'timeout': timeout, 'trust_env': False, 'follow_redirects': False}
        if self.transport is not None:
            kwargs['transport'] = self.transport
        elif proxy:
            kwargs['proxy'] = proxy
        return httpx.AsyncClient(**kwargs)

    async def _fetch(self, account_id, base, headers, gateway):
        pool = self.proxy_pool if (self.proxy_pool and self.proxy_pool.enabled and self.transport is None) else None
        failed: set[str] = set()
        attempts = 0
        while True:
            lease = None
            if pool is not None:
                if attempts < 2:
                    lease = await pool.select(account_id, exclude=failed)
                elif not pool.allow_direct:
                    raise ProxyUnavailable('代理池候选代理均不可用')
            proxy = lease.url if lease else None
            started = time.monotonic()
            try:
                async with self._client(proxy=proxy) as client:
                    if gateway:
                        response = await client.get(base+'/agenticmetering/v1/get-available-entitlement-units',
                                                    headers=headers | {'Accept':'application/json'})
                    else:
                        response = await client.post(base+'/integration/quick-work/user-info',
                                                     json={'excludeUserInfo':True}, headers=headers)
                if lease is not None:
                    await pool.report_success(account_id, lease.url,
                                              latency_ms=round((time.monotonic() - started) * 1000))
                return response
            except (httpx.HTTPError, OSError) as err:
                if lease is not None:
                    await pool.report_failure(account_id, lease.url, reason=type(err).__name__)
                    failed.add(lease.url)
                    attempts += 1
                    if attempts < 2 or pool.allow_direct:
                        continue
                raise

    async def refresh(self, account_id):
        try:
            credentials = await self.auth.credentials(account_id)
            base = trusted_url(credentials['tenantUrl']).rstrip('/')
            headers = {'Authorization':'Bearer '+credentials['access_token']}
            gateway = credentials['provider'] in ('gateway','social_gateway')
            response = await self._fetch(account_id, base, headers, gateway)
            if response.status_code != 200:
                result = {'status':'unavailable','reason':f'上游额度接口 HTTP {response.status_code}',
                          'updated_at':time.time()}
            else:
                data = response.json()
                result = normalize_usage(gateway_usage(data) if gateway else data.get('usageSummary'))
                if gateway:
                    result['unit']='agent_minutes'
        except (AuthError, ProxyUnavailable, httpx.HTTPError, OSError, ValueError, TypeError, KeyError):
            result = {'status':'unavailable','reason':'暂时无法读取原生额度','updated_at':time.time()}
        self.cache[account_id] = result
        return result

    def cached(self,account_id):
        return self.cache.get(account_id,{'status':'unavailable','reason':'尚未刷新额度'})
