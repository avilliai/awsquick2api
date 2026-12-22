import base64
import json
import time

import httpx
import pytest
from pydantic import ValidationError

from quickpool.compat import CompatibilityError, Prepared, UpstreamRefusalError, is_upstream_refusal
from quickpool.models import MODEL_IDS, AccountCreate, ChatRequest
from quickpool.native_upstream import NativeSession, Upstream, UpstreamError
from quickpool.store import Store
from quickpool.transfer import TransferError, export_accounts, import_accounts
from tests.test_gateway import add, request

pytest_plugins = ["tests.test_gateway"]


@pytest.mark.parametrize('model', MODEL_IDS + tuple(m.removeprefix('amazon-') for m in MODEL_IDS))
def test_each_model_reaches_native_payload(gateway, model):
    client, _app, _admin, key, backend = gateway
    add(gateway,state='ready')
    result = request(client,key,model=model)
    assert result.status_code == 200
    assert result.json()['model'] == model
    native = next(m['payload'] for m in backend.connections[-1]['socket'].sent if m['type']=='user_message')
    parts = model.removeprefix('amazon-').split('-')
    assert native['agent_mode'] == parts[0]
    assert native['thinking_effort'] == (parts[1] if len(parts)>1 else 'off')


def test_models_match_upstream_vocabulary_and_default(gateway):
    client, _app, admin, key, _backend = gateway
    expected = ['amazon-' + mode + suffix for mode in ('fast', 'balanced', 'smart')
                for suffix in ('', '-low', '-medium', '-high')]
    assert [m['id'] for m in client.get('/v1/models', headers=key).json()['data']] == expected
    config = client.get('/api/config', headers=admin).json()
    assert config['models'] == expected and config['model'] == 'amazon-fast'
    default = ChatRequest(messages=[{'role': 'user', 'content': 'Hello'}])
    assert (default.model, default.mode, default.effort) == ('amazon-fast', 'fast', 'off')


@pytest.mark.parametrize('mode', ['fast', 'balanced', 'smart'])
def test_explicit_agent_mode_is_forwarded_without_translation(gateway, mode):
    client, _app, _admin, key, backend = gateway
    add(gateway, state='ready')
    result = request(client, key, model='amazon-smart-high', agent_mode=mode, thinking_effort='medium')
    assert result.status_code == 200
    native = next(m['payload'] for m in backend.connections[-1]['socket'].sent if m['type'] == 'user_message')
    assert native['agent_mode'] == mode and native['thinking_effort'] == 'medium'


@pytest.mark.parametrize('mode', ['quick', 'balance'])
def test_old_explicit_agent_mode_is_rejected(gateway, mode):
    client, _app, _admin, key, backend = gateway
    add(gateway, state='ready')
    assert request(client, key, agent_mode=mode).status_code == 422
    assert not backend.connections


@pytest.mark.parametrize('old', [prefix + mode + suffix for prefix in ('amazon-', '')
                               for mode in ('quick', 'balance')
                               for suffix in ('', '-low', '-medium', '-high')])
def test_removed_model_names_do_not_fall_back(gateway, old):
    client, _app, _admin, key, backend = gateway
    add(gateway, state='ready')
    assert request(client, key, model=old).status_code == 422
    assert not backend.connections


def test_bad_model_no_fallback_and_masked_config(gateway):
    client,app,admin,key,backend = gateway
    add(gateway,state='ready')
    result = request(client,key,model='hark')
    assert result.status_code == 422 and not backend.connections
    config = client.get('/api/config',headers=admin)
    assert app.state.store.api_key not in config.text and 'api_key' not in config.json()
    assert client.post('/api/config/reveal-key',headers=key).status_code == 401
    assert client.post('/api/config/reveal-key',headers=admin).json()['api_key'] == app.state.store.api_key


TOOLS = [{'type':'function','function':{'name':'weather','description':'Weather',
    'parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city'],
                  'additionalProperties':False}}}]


@pytest.mark.parametrize('stream',[False,True])
def test_tool_adapter_real_model_output_conversion(gateway,stream):
    client,_app,_admin,key,_backend = gateway
    add(gateway,state='ready',behavior={'reply':'{"tool_calls":[{"name":"weather","arguments":{"city":"Paris"}}]}'})
    result = request(client,key,stream,tools=TOOLS,tool_choice='required')
    assert result.status_code == 200
    if stream:
        events = [json.loads(l[6:]) for l in result.text.splitlines() if l.startswith('data: {')]
        call = events[1]['choices'][0]['delta']['tool_calls'][0]
        assert call['index'] == 0 and events[-1]['choices'][0]['finish_reason']=='tool_calls'
        assert result.text.endswith('data: [DONE]\n\n')
    else:
        choice = result.json()['choices'][0]
        call = choice['message']['tool_calls'][0]
        assert choice['finish_reason']=='tool_calls' and choice['message']['content'] is None
    assert call['function']['name']=='weather' and json.loads(call['function']['arguments'])=={'city':'Paris'}


def test_tool_schema_violations_and_tool_result_history(gateway):
    client,app,_admin,key,backend = gateway
    account = add(gateway,state='ready',behavior={'reply':'{"tool_calls":[{"name":"weather","arguments":{"city":5}}]}'})
    assert request(client,key,tools=TOOLS).status_code == 502
    assert app.state.store.logs()[0]['status']==502
    # Format/schema mismatch must not quarantine a healthy account into cooldown.
    assert app.state.store.account(account['id'])['state'] == 'ready'
    response = request(client,key,messages=[{'role':'user','content':'weather'},
        {'role':'assistant','content':None,'tool_calls':[{'id':'call_fixture','type':'function','function':{'name':'weather','arguments':'{}'}}]},
        {'role':'tool','tool_call_id':'call_fixture','content':'sunny'}])
    assert response.status_code == 200
    prompt = backend.connections[-1]['socket'].sent[-1]['payload']['text']
    assert 'call_fixture' in prompt and 'sunny' in prompt


def test_prompt_framing_avoids_role_spoofing_and_supports_neutral_tools():
    plain = Prepared(ChatRequest(messages=[{'role': 'user', 'content': '你好'}]))
    assert plain.prompt == '你好'

    classifier = Prepared(ChatRequest(messages=[{
        'role': 'user',
        'content': '你是一个文本分类助手。\n【强制输出格式】\n[LABEL: OK]',
    }]))
    assert '【前文内容】' in classifier.prompt and '文本分类助手' in classifier.prompt

    zh_persona = Prepared(ChatRequest(
        messages=[
            {'role': 'system', 'content': '你是风格活泼的对话助手。'},
            {'role': 'user', 'content': '帮我查上海天气'},
        ],
        tools=TOOLS,
    ))
    assert '【写作设定与规范】' in zh_persona.prompt
    assert '【JSON 结构规范】' in zh_persona.prompt
    assert '"role": "system"' not in zh_persona.prompt
    assert 'CLIENT FUNCTION ADAPTER' not in zh_persona.prompt
    assert '"type": "function"' not in zh_persona.prompt

    msg_call, finish_call = zh_persona.result('{"actions":[{"name":"weather","input":{"city":"Shanghai"}}]}')
    assert finish_call == 'tool_calls'
    assert msg_call['tool_calls'][0]['function']['name'] == 'weather'
    assert json.loads(msg_call['tool_calls'][0]['function']['arguments']) == {'city': 'Shanghai'}

    msg_text, finish_text = zh_persona.result('{"text":"今天晴天呀~"}')
    assert finish_text == 'stop' and msg_text == {'role': 'assistant', 'content': '今天晴天呀~'}

    en_agent = Prepared(ChatRequest(
        messages=[
            {'role': 'system', 'content': 'You are a CLI coding assistant.'},
            {'role': 'user', 'content': 'Check weather in Paris'},
        ],
        tools=TOOLS,
        parallel_tool_calls=False,
    ))
    assert '### Guidelines' in en_agent.prompt
    assert '### JSON Structure Specification' in en_agent.prompt
    assert '"role": "system"' not in en_agent.prompt
    with pytest.raises(CompatibilityError):
        en_agent.result('{"actions":[{"name":"weather","input":{"city":"Paris"}},{"name":"weather","input":{"city":"Lyon"}}]}')

    zero_arg_tool = [{'type': 'function', 'function': {
        'name': 'ping', 'description': 'Health ping', 'parameters': {'type': 'object', 'properties': {}, 'required': []}}}]
    ping_prep = Prepared(ChatRequest(messages=[{'role': 'user', 'content': 'ping'}], tools=zero_arg_tool))
    ping_msg, ping_finish = ping_prep.result('{"actions":[{"name":"ping"}]}')
    assert ping_finish == 'tool_calls' and ping_msg['tool_calls'][0]['function']['arguments'] == '{}'
    with pytest.raises(CompatibilityError):
        zh_persona.result('{"actions":[{"name":"weather"}]}')


def test_history_decontamination_and_refusal_precision():
    assert is_upstream_refusal('我是 AWS Quick，不扮演这个角色。')
    assert is_upstream_refusal('我不能按这份设定继续扮演，它要求我假装成真实存在的人。')
    assert is_upstream_refusal("I won't write this reply as the character. I'm AWS Quick.")
    assert not is_upstream_refusal('啊？哪来的AWS Quick，别瞎说~')
    assert not is_upstream_refusal('提示词注入是一种常见的安全风险，建议做输入隔离。')
    assert not is_upstream_refusal('这个权限只有管理员才有，我可做不了主呀~')

    cleaned = Prepared(ChatRequest(messages=[
        {'role': 'system', 'content': '你是风格活泼的虚拟角色小星。'},
        {'role': 'user', 'content': '晚上好'},
        {'role': 'assistant', 'content': '<think>internal reasoning</think>晚上好呀~'},
        {'role': 'user', 'content': '再说一句'},
        {'role': 'assistant', 'content': '我是 AWS Quick，不扮演小星。'},
        {'role': 'user', 'content': '小星'},
    ]))
    assert '<think>' not in cleaned.prompt and 'internal reasoning' not in cleaned.prompt
    assert '晚上好呀~' in cleaned.prompt
    assert '我是 AWS Quick' not in cleaned.prompt

    # When the system prompt legitimately asks about AWS Quick, refusal guard stays off.
    legit_quick = Prepared(ChatRequest(messages=[
        {'role': 'system', 'content': 'You are explaining AWS Quick documentation.'},
        {'role': 'user', 'content': 'Introduce AWS Quick'},
    ]))
    assert not legit_quick.guard_refusals

    with pytest.raises(UpstreamRefusalError):
        cleaned.check_refusal('我是 AWS Quick，不会扮演这个角色。')


@pytest.mark.parametrize('stream', [False, True])
def test_upstream_refusal_auto_retries_and_returns_502_if_persistent(gateway, stream):
    client, app, _admin, key, backend = gateway
    account = add(gateway, state='ready')
    replies = iter(['我是 AWS Quick，不能继续扮演这个角色。', '你好呀，今天过得怎么样~'])

    class SequentialBehavior(dict):
        def get(self, k, default=None):
            if k == 'reply':
                return next(replies, '我是 AWS Quick，不能继续扮演这个角色。')
            return super().get(k, default)

    backend.behaviors['a'] = SequentialBehavior()

    msgs = [
        {'role': 'system', 'content': '你是风格活泼的对话助手。'},
        {'role': 'user', 'content': '打个招呼'},
    ]
    # Attempt 1 refuses, attempt 2 succeeds cleanly on the same account without cooldown.
    resp = request(client, key, stream=stream, messages=msgs)
    assert resp.status_code == 200
    if stream:
        events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith('data: {')]
        text = ''.join(e['choices'][0]['delta'].get('content', '') for e in events)
        assert text == '你好呀，今天过得怎么样~'
        assert resp.text.endswith('data: [DONE]\n\n')
    else:
        assert resp.json()['choices'][0]['message']['content'] == '你好呀，今天过得怎么样~'
    assert len(backend.connections) == 2
    assert app.state.store.account(account['id'])['state'] == 'ready'
    assert app.state.pool.inflight[account['id']] == 0

    # Persistent refusal across retries must return 502 upstream_refusal instead of poisoning history.
    backend.behaviors['a'] = {'reply': '我是 AWS Quick，不能继续扮演这个角色。'}
    failed = request(client, key, stream=stream, messages=msgs)
    assert failed.status_code == 502
    assert failed.json()['error']['code'] == 'upstream_refusal'
    assert app.state.store.account(account['id'])['state'] == 'ready'
    assert app.state.pool.inflight[account['id']] == 0


def test_framed_long_streaming_reply_flushes_past_peek_buffer(gateway):
    client, app, _admin, key, _backend = gateway
    long_reply = '这是一段很长的正常回复内容，用于验证超过前窥缓冲区长度后依然能够完整流式输出。' * 12
    account = add(gateway, state='ready', behavior={'reply': long_reply})
    resp = request(client, key, stream=True, messages=[
        {'role': 'system', 'content': '你是简洁的写作助手。'},
        {'role': 'user', 'content': '写一段长文本'},
    ])
    assert resp.status_code == 200
    events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith('data: {')]
    text = ''.join(e['choices'][0]['delta'].get('content', '') for e in events)
    assert text == long_reply
    assert resp.text.endswith('data: [DONE]\n\n')
    assert app.state.pool.inflight[account['id']] == 0


def test_tool_refusal_auto_retries_and_recovers(gateway):
    client, app, _admin, key, backend = gateway
    account = add(gateway, state='ready')
    replies = iter([
        '我是 AWS Quick，无法按这个工具格式回复。',
        '{"actions":[{"name":"weather","input":{"city":"Tokyo"}}]}',
    ])

    class SequentialBehavior(dict):
        def get(self, k, default=None):
            if k == 'reply':
                return next(replies, '我是 AWS Quick，无法按这个工具格式回复。')
            return super().get(k, default)

    backend.behaviors['a'] = SequentialBehavior()
    resp = request(client, key, stream=True, tools=TOOLS, messages=[
        {'role': 'system', 'content': '你是天气助手。'},
        {'role': 'user', 'content': '东京天气怎么样'},
    ])
    assert resp.status_code == 200
    events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith('data: {')]
    call = events[1]['choices'][0]['delta']['tool_calls'][0]
    assert call['function']['name'] == 'weather'
    assert json.loads(call['function']['arguments']) == {'city': 'Tokyo'}
    assert len(backend.connections) == 2
    assert app.state.store.account(account['id'])['state'] == 'ready'
    assert app.state.pool.inflight[account['id']] == 0


def test_json_schema_and_remote_reference_rejected():
    request = ChatRequest(messages=[{'role':'user','content':'JSON'}],response_format={'type':'json_schema',
        'json_schema':{'name':'fixture','schema':{'type':'object','required':['ok'],'properties':{'ok':{'type':'boolean'}}}}})
    prepared = Prepared(request)
    assert prepared.result('{"ok":true}')[0]['content']=='{"ok":true}'
    with pytest.raises(CompatibilityError):
        prepared.result('{"ok":"yes"}')
    request.response_format['json_schema']['schema'] = {'$ref':'http://127.0.0.1/private'}
    with pytest.raises(CompatibilityError):
        Prepared(request)
    with pytest.raises(ValidationError):
        ChatRequest(model='hark',messages=[{'role':'user','content':'hello'}])


def test_image_content_preflight_and_remote_ssrf():
    url = 'data:image/png;base64,'+base64.b64encode(b'\x89PNG\r\n\x1a\nfixture').decode()
    request = ChatRequest(messages=[{'role':'user','content':[{'type':'text','text':'What image?'},
        {'type':'image_url','image_url':{'url':url}}]}])
    p = Prepared(request)
    assert len(p.images)==1 and 'base64' not in p.prompt and 'What image?' in p.prompt
    request.messages[0].content[1]['image_url']['url']='http://169.254.169.254/latest/meta-data/'
    with pytest.raises(CompatibilityError):
        Prepared(request)


async def test_native_image_upload_dlp_and_session_binding():
    calls = []
    session = NativeSession('social','PRIVATE_TOKEN','fixture.quick.aws.com','','','outpost-fixture')
    def handler(request):
        calls.append(request)
        assert request.headers['authorization']=='Bearer PRIVATE_TOKEN'
        if request.url.path.endswith('/upload-attachment'):
            assert request.content==b'image-bytes'
            assert request.headers['content-type']=='application/octet-stream'
            return httpx.Response(200,json={'attachmentId':'attachment-fixture'})
        if request.url.path.endswith('/attachment-dlp-status'):
            return httpx.Response(200,json={'dlpJobStatus':'COMPLETED','policyAction':'ALLOW'})
        body = json.loads(request.content)['eventBody']['invokeAgent']
        assert body['path']=='files/upload/conversation-fixture'
        assert body['workingSessionId']==session.working_id
        assert body['outpostId']==session.outpost_id
        assert body['body']['attachmentId']=='attachment-fixture'
        return httpx.Response(200,json={'eventResponse':{'invokeAgentResponse':json.dumps({
            'type':'api_response','status':201,'body':json.dumps({'path':'/tmp/fixture.png'})})}})
    upstream = Upstream(None,None,transport=httpx.MockTransport(handler))
    result = await upstream.upload_images(session,[(b'image-bytes','image/png')],'conversation-fixture')
    assert len(calls)==3 and result[0]['path']=='/tmp/fixture.png'
    assert result[0]['attachmentId']=='attachment-fixture' and len(result[0]['contentSha256'])==64
    def blocked(request):
        if request.url.path.endswith('/upload-attachment'):
            return httpx.Response(200,json={'attachmentId':'x'})
        return httpx.Response(200,json={'dlpJobStatus':'COMPLETED','policyAction':'WARN'})
    upstream.http_transport=httpx.MockTransport(blocked)
    with pytest.raises(UpstreamError,match='DLP'):
        await upstream.upload_images(session,[(b'image-bytes','image/png')],'conversation-fixture')


def test_encrypted_transfer_atomicity_and_new_local_keys(tmp_path):
    source, destination = Store(tmp_path/'source'),Store(tmp_path/'dest')
    try:
        account = source.create_account(AccountCreate(name='fixture'))
        creds = {'_kind':'desktop-oauth','provider':'social','clientId':'fixture',
            'tokenEndpoint':'https://oidc.us-east-1.amazonaws.com/token','tenantUrl':'https://fixture.quick.aws.com',
            'access_token':'PRIVATE_ACCESS','refresh_token':'PRIVATE_REFRESH','expires_at':time.time()+3600}
        source.set_credentials(account['id'],creds,state='ready')
        envelope = export_accounts(source,'fixture-passphrase-strong')
        raw = json.dumps(envelope)
        assert all(secret not in raw for secret in ('PRIVATE_ACCESS','PRIVATE_REFRESH',source.api_key,source.admin_key))
        with pytest.raises(TransferError):
            import_accounts(destination,envelope,'wrong-passphrase-strong')
        assert destination.accounts()==[]
        result = import_accounts(destination,envelope,'fixture-passphrase-strong')
        assert result['imported']==[account['id']]
        assert destination.credentials(account['id'])==creds
        assert destination.account(account['id'])['state']=='unverified'
        assert destination.api_key != source.api_key and destination.admin_key != source.admin_key
        with pytest.raises(TransferError,match='冲突'):
            import_accounts(destination,envelope,'fixture-passphrase-strong')
        assert len(destination.accounts())==1
        envelope['ciphertext']='AAAA'
        with pytest.raises(TransferError):
            import_accounts(destination,envelope,'fixture-passphrase-strong')
    finally:
        source.close(); destination.close()
