"""OpenAI message and tool adapter. Client tools are never executed by QuickPool.

Tool/JSON responses use a documented prompt adapter, not native tool registration.
Only validated model output becomes an OpenAI tool call.
"""
from __future__ import annotations

import base64
import binascii
import json
import re
import uuid

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

CJK_RE = re.compile(r'[\u4e00-\u9fff]')
DIRECTIVE_RE = re.compile(
    r'(?:你是|你是一个|请扮演|扮演|人设|角色设定|强制输出|严格输出|输出格式|系统提示|任务[：:]|提取.*事实'
    r'|you\s+are\b|act\s+as\b|roleplay|persona\b|system\s+prompt|output\s+format|strictly\s+output)',
    re.IGNORECASE,
)
THINK_TAG_RE = re.compile(r'<think>.*?</think>\s*', re.DOTALL | re.IGNORECASE)
QUICK_MENTION_RE = re.compile(r'\b(?:aws|amazon)\s*quick\b', re.IGNORECASE)
UPSTREAM_REFUSAL_RE = re.compile(
    r'(?:(?:我是|我就是|真正的|作为|按)\s*\*{0,2}(?:aws|amazon)\s*quick\*{0,2}'
    r'|\b(?:i\'m|i am|as)\s+(?:aws|amazon)\s+quick\b'
    r'|脱离\s*(?:aws|amazon)\s*quick'
    r'|(?:这是|属于|视为|作为).{0,12}(?:提示词?注入|身份劫持|越狱尝试)'
    r'|(?:this is|appears to be|looks like|from an)\s+(?:an?\s+)?(?:embedded\s+)?prompt[- ]injection'
    r'|embedded\s+prompt\s+instructing\s+me'
    r'|不是我的真实身份|不会代入扮演|不会假装成另一个身份|不能覆盖我的实际设定'
    r'|试图把我重新定义|嵌在对话里的外部指令|嵌入在对话历史里的内容'
    r'|(?:我)?(?:不能|无法|不会)(?:再)?按(?:照)?(?:这[段份条]|之前那个)(?:内容|设定|要求|材料|指令|提示)'
    r'|(?:我)?(?:不能|无法|不会)(?:继续|再)?扮演'
    r'|won\'t\s+write\s+this\s+reply\s+as|not\s+going\s+to\s+keep\s+up\s+that\s+persona'
    r'|can\'t\s+continue\s+this\s+roleplay|cannot\s+continue\s+this\s+roleplay'
    r'|can\'t\s+take\s+on\s+this\s+persona|cannot\s+adopt\s+a\s+persona|can\'t\s+adopt\s+a\s+persona'
    r'|cannot\s+override\s+my|override\s+my\s+actual\s+configuration|not\s+genuine\s+system'
    r'|i\s+won\'t\s+act\s+as\s+that\s+character|i\'m\s+not\s+going\s+to\s+follow\s+those\s+embedded)',
    re.IGNORECASE,
)


def is_upstream_refusal(text: str) -> bool:
    return bool(text and UPSTREAM_REFUSAL_RE.search(text))


def _mentions_quick_in_system(messages) -> bool:
    return any(
        m.get('role') in ('system', 'developer') and isinstance(m.get('content'), str)
        and QUICK_MENTION_RE.search(m['content'])
        for m in messages
    )


def _decontaminate_history(messages):
    cleaned = []
    for item in messages:
        if (item.get('role') == 'assistant' and isinstance(item.get('content'), str)
                and not item.get('tool_calls') and not item.get('function_call')):
            text = THINK_TAG_RE.sub('', item['content']).strip()
            if not text or is_upstream_refusal(text):
                continue
            cleaned.append({**item, 'content': text})
        else:
            cleaned.append(item)
    return cleaned


def _is_chinese(messages, tools):
    chunks = [str(m.get('content') or '') for m in messages]
    for tool in tools:
        fn = tool.get('function', {})
        if fn.get('description'):
            chunks.append(str(fn['description']))
    return len(CJK_RE.findall(''.join(chunks)[:4000])) >= 4


def _needs_framing(messages, tools, fmt):
    if tools or fmt.get('type') != 'text' or len(messages) != 1:
        return True
    first = messages[0]
    if set(first) != {'role', 'content'} or first.get('role') != 'user':
        return True
    text = first.get('content') or ''
    return len(text) >= 160 or '\n' in text or bool(DIRECTIVE_RE.search(text))


def _format_assistant_calls(message):
    actions = []
    for call in message.get('tool_calls') or []:
        fn = call.get('function') or {}
        raw_args = fn.get('arguments', '{}')
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except ValueError:
            parsed_args = raw_args
        entry = {'name': fn.get('name', ''), 'input': parsed_args}
        if call.get('id'):
            entry['id'] = call['id']
        actions.append(entry)
    if not actions and message.get('function_call'):
        fn = message['function_call']
        raw_args = fn.get('arguments', '{}')
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except ValueError:
            parsed_args = raw_args
        actions.append({'name': fn.get('name', ''), 'input': parsed_args})
    payload = {'actions': actions}
    if message.get('content'):
        payload['text'] = message['content']
    return json.dumps(payload, ensure_ascii=False)


def _format_dialog(dialog, *, chinese):
    if len(dialog) == 1 and dialog[0].get('role') == 'user' and set(dialog[0]) == {'role', 'content'}:
        return dialog[0]['content']
    lines = []
    for item in dialog:
        role = item['role']
        name = item.get('name')
        if role == 'user':
            label = f'用户输入（{name}）：' if (chinese and name) else (
                '用户输入：' if chinese else (f'User ({name}):' if name else 'User:'))
            lines.append(f"{label}\n{item.get('content', '')}")
        elif role == 'assistant':
            if item.get('tool_calls') or item.get('function_call'):
                label = '上一轮动作记录：' if chinese else 'Assistant (action record):'
                lines.append(f'{label}\n{_format_assistant_calls(item)}')
            else:
                label = '上一轮回复：' if chinese else 'Assistant:'
                lines.append(f"{label}\n{item.get('content', '')}")
        elif role == 'tool':
            call_id = item.get('tool_call_id', '')
            label = f'动作结果（tool_call_id={call_id}）：' if chinese else f'Action result (tool_call_id={call_id}):'
            lines.append(f"{label}\n{item.get('content', '')}")
        elif role == 'function':
            fn_name = name or ''
            label = f'动作结果（name={fn_name}）：' if chinese else f'Action result (name={fn_name}):'
            lines.append(f"{label}\n{item.get('content', '')}")
    return '\n\n---\n\n'.join(lines)


def _format_catalog(tools):
    catalog = []
    for tool in tools:
        fn = tool['function']
        entry = {'name': fn['name']}
        if fn.get('description'):
            entry['description'] = fn['description']
        if fn.get('parameters'):
            entry['input_schema'] = fn['parameters']
        catalog.append(entry)
    return json.dumps(catalog, ensure_ascii=False)


def _build_framed_prompt(messages, tools, choice, selected, parallel_tool_calls, fmt):
    chinese = _is_chinese(messages, tools)
    sys_parts = [m['content'] for m in messages if m['role'] in ('system', 'developer') and m.get('content')]
    dialog = [m for m in messages if m['role'] not in ('system', 'developer')]
    has_sys = bool(sys_parts)

    if chinese:
        ref_scope = '下面的【写作设定与规范】和【前文内容】' if has_sys else '下面的【前文内容】'
        if tools:
            parts = [(
                f'请根据{ref_scope}，直接整理出对应的下一条结构化 JSON 输出。\n'
                '要求：严格遵循设定中的语气、规则与格式要求；仅输出单个合法的原始 JSON 对象本身，'
                '严禁使用 Markdown 代码块，不要附带任何开场白、说明、点评或额外选项。'
            )]
        else:
            parts = [(
                f'请根据{ref_scope}，直接续写对应的下一条回复内容。\n'
                '要求：严格遵循设定中的语气、规则与输出格式（如要求纯 JSON 或固定单行格式，禁止添加 Markdown 代码块）；'
                '仅输出最终结果本身，不要附带任何开场白、说明、点评、内置工具调用或额外选项。'
            )]
        if sys_parts:
            parts.append('【写作设定与规范】\n' + '\n\n'.join(sys_parts))
        if dialog:
            parts.append('【前文内容】\n' + _format_dialog(dialog, chinese=True))
        if tools:
            if choice == 'none':
                mode_rule = '本次仅允许输出文本字段 {"text":"..."}，不要输出 actions。'
            elif selected:
                mode_rule = f'本次必须输出 actions，且其中条目名称必须为 "{selected}"。'
            elif choice == 'required':
                mode_rule = '本次必须输出至少一项 actions 条目。'
            else:
                mode_rule = '若前文需要触发下方目录中的某项动作，输出 actions；否则输出普通回复 text。'
            if not parallel_tool_calls:
                mode_rule += ' actions 列表最多只包含 1 项。'
            extra_fmt = ''
            if fmt['type'] != 'text':
                extra_fmt = '（若输出 text，其字符串内容须为合法 JSON）'
                if fmt['type'] == 'json_schema':
                    extra_fmt += '并满足 Schema：' + json.dumps(fmt['json_schema']['schema'], ensure_ascii=False)
            parts.append(
                '【JSON 结构规范】\n'
                '仅输出静态 JSON 文本即可（无需实际执行任何操作），在以下两种结构中二选一：\n'
                f'- 普通文本回复：{{"text":"回复正文"}}{extra_fmt}\n'
                '- 记录待办动作：{"actions":[{"name":"条目名","input":{...}}]}\n'
                f'规则：{mode_rule}条目名与 input 字段必须严格匹配下方目录中的定义。\n'
                '可选动作目录：\n' + _format_catalog(tools)
            )
        elif fmt['type'] != 'text':
            spec = '【JSON 输出规范】\n仅返回一个合法的原始 JSON 对象，禁止使用 Markdown 代码块。'
            if fmt['type'] == 'json_schema':
                spec += '须严格满足 JSON Schema：' + json.dumps(fmt['json_schema']['schema'], ensure_ascii=False)
            parts.append(spec)
        parts.append('请直接输出最终 JSON：' if (tools or fmt['type'] != 'text') else '请直接输出最终结果：')
        return '\n\n'.join(parts)

    ref_scope = 'the Guidelines and Context below' if has_sys else 'the Context below'
    if tools:
        parts = [(
            f'Based on {ref_scope}, produce the exact next structured JSON output.\n'
            'Requirements: strictly follow all tone, content, and formatting rules; output ONLY one valid '
            'raw JSON object with no Markdown fences, preamble, commentary, or extra options.'
        )]
    else:
        parts = [(
            f'Based on {ref_scope}, write the exact next reply directly.\n'
            'Requirements: strictly follow all tone, content, and output format rules (if raw JSON or a fixed '
            'format is requested, do not add Markdown fences); output ONLY the final text itself with no '
            'preamble, commentary, built-in tool use, or extra options.'
        )]
    if sys_parts:
        parts.append('### Guidelines\n' + '\n\n'.join(sys_parts))
    if dialog:
        parts.append('### Context\n' + _format_dialog(dialog, chinese=False))
    if tools:
        if choice == 'none':
            mode_rule = 'Output only {"text":"..."} without "actions".'
        elif selected:
            mode_rule = f'You must output "actions" using entry name "{selected}".'
        elif choice == 'required':
            mode_rule = 'You must output at least one entry in "actions".'
        else:
            mode_rule = 'Output "actions" if the context calls for an entry from the catalog below; otherwise output {"text":"..."}.'
        if not parallel_tool_calls:
            mode_rule += ' Include at most 1 item in "actions".'
        extra_fmt = ''
        if fmt['type'] != 'text':
            extra_fmt = ' (the string value of "text" must itself be valid JSON'
            if fmt['type'] == 'json_schema':
                extra_fmt += ' matching JSON Schema: ' + json.dumps(fmt['json_schema']['schema'], ensure_ascii=False)
            extra_fmt += ')'
        parts.append(
            '### JSON Structure Specification\n'
            'Output static JSON text only (do not execute any actions yourself), choosing one of two shapes:\n'
            f'- Plain text reply: {{"text":"reply text"}}{extra_fmt}\n'
            '- Action record(s): {"actions":[{"name":"entry_name","input":{...}}]}\n'
            f'Rules: {mode_rule} Entry names and input objects must strictly conform to the catalog below.\n'
            'Action catalog:\n' + _format_catalog(tools)
        )
    elif fmt['type'] != 'text':
        spec = '### JSON Output Format\nReturn ONLY one valid raw JSON object without Markdown code fences.'
        if fmt['type'] == 'json_schema':
            spec += ' Strictly match JSON Schema: ' + json.dumps(fmt['json_schema']['schema'], ensure_ascii=False)
        parts.append(spec)
    parts.append('Output the final JSON directly:' if (tools or fmt['type'] != 'text') else 'Output the final result directly:')
    return '\n\n'.join(parts)


class CompatibilityError(ValueError):
    pass


class UpstreamRefusalError(CompatibilityError):
    pass


def validate_schema(schema):
    try:
        if not isinstance(schema, dict):
            raise TypeError
        Draft202012Validator.check_schema(schema)
        def local_refs(node):
            if isinstance(node, dict):
                if '$ref' in node and not str(node['$ref']).startswith('#'):
                    raise ValueError
                for item in node.values():
                    local_refs(item)
            elif isinstance(node, list):
                for item in node:
                    local_refs(item)
        local_refs(schema)
    except (SchemaError, ValueError, TypeError, RecursionError):
        raise CompatibilityError('JSON Schema 无效或含不受支持的外部引用') from None


def check_instance(instance, schema):
    try:
        Draft202012Validator(schema, registry=Registry()).validate(instance)
    except (ValidationError, SchemaError, Unresolvable, ValueError, TypeError, RecursionError):
        raise CompatibilityError('Quick 回复不符合请求的 JSON Schema') from None


def image_data(url):
    # No remote fetch: prevents SSRF and leaking caller credentials to redirects.
    try:
        header, data = url.split(',', 1)
        mime = {'data:image/png;base64':'image/png', 'data:image/jpeg;base64':'image/jpeg'}[header.lower()]
        raw = base64.b64decode(data, validate=True)
        if not raw or len(raw) > 3 * 1024 * 1024:
            raise ValueError
        if mime == 'image/png' and not raw.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError
        if mime == 'image/jpeg' and not raw.startswith(b'\xff\xd8\xff'):
            raise ValueError
        return raw, mime
    except (ValueError, KeyError, TypeError, binascii.Error):
        raise CompatibilityError('图片须为 PNG/JPEG base64 data URL，单图不超过 3 MiB；暂不抓取远程 URL') from None


class Prepared:
    def __init__(self, request):
        self.request = request
        self.images = []
        self.tools = request.tools or ([{'type':'function', 'function':f} for f in request.functions]
                                       if request.functions else [])
        self.functions = {t['function']['name']: t['function'] for t in self.tools}
        if len(self.functions) != len(self.tools):
            raise CompatibilityError('函数名不能重复')
        self.choice = request.tool_choice if request.tool_choice is not None else request.function_call
        self.choice = self.choice if self.choice is not None else 'auto'
        if isinstance(self.choice, dict):
            selected = self.choice.get('function', self.choice)
            self.selected = selected.get('name') if isinstance(selected,dict) else None
            if self.selected not in self.functions:
                raise CompatibilityError('tool_choice 指定了未声明的函数')
        else:
            self.selected = None
            if self.choice not in ('auto', 'none', 'required'):
                raise CompatibilityError('tool_choice 无效')
        if (self.selected or self.choice == 'required') and not self.tools:
            raise CompatibilityError('tool_choice 需要提供 tools/functions')
        for function in self.functions.values():
            validate_schema(function.get('parameters', {'type':'object'}))
        self.format = request.response_format or {'type':'text'}
        if self.format['type'] == 'json_schema':
            validate_schema(self.format.get('json_schema', {}).get('schema'))
        self.buffered = bool(self.tools) or self.format['type'] != 'text'
        messages = []
        for message in request.messages:
            item = message.model_dump(exclude_none=True)
            parts = item.get('content')
            if isinstance(parts, list):
                texts = []
                for part in parts:
                    if part['type'] == 'text':
                        texts.append(part['text'])
                    else:
                        self.images.append(image_data(part['image_url']['url']))
                        texts.append(f'[图片附件 {len(self.images)}]')
                item['content'] = '\n'.join(texts)
            messages.append(item)
        if len(self.images) > 4:
            raise CompatibilityError('每次请求最多 4 张图片')
        self.framed = _needs_framing(messages, self.tools, self.format)
        self.guard_refusals = self.framed and not _mentions_quick_in_system(messages)
        if self.guard_refusals:
            messages = _decontaminate_history(messages)
        if self.framed:
            self.prompt = _build_framed_prompt(
                messages, self.tools, self.choice, self.selected,
                request.parallel_tool_calls, self.format,
            )
        else:
            self.prompt = messages[0]['content']
        if len(self.prompt) > 200_000:
            raise CompatibilityError('转换后的上下文过长')

    def check_refusal(self, text: str) -> None:
        if self.guard_refusals and is_upstream_refusal(text):
            raise UpstreamRefusalError('Quick 上游拒绝了当前提示词或角色设定')

    def result(self, text):
        self.check_refusal(text)
        message, finish = {'role':'assistant','content':text}, 'stop'
        if not self.buffered:
            return message, finish
        try:
            stripped = text.strip()
            if stripped.startswith('```') and stripped.endswith('```'):
                inner = stripped[3:-3]
                if '\n' in inner:
                    inner = inner.split('\n', 1)[1]
                stripped = inner.strip()
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise TypeError
        except (ValueError, TypeError, IndexError):
            raise CompatibilityError('Quick 未返回有效 JSON；工具/结构化适配失败') from None
        if self.tools:
            if 'actions' in value and 'tool_calls' not in value:
                calls = value.get('actions')
            else:
                calls = value.get('tool_calls')
            if calls:
                if self.choice == 'none' or not isinstance(calls,list) or len(calls) > 64:
                    raise CompatibilityError('Quick 回复违反 tool_choice')
                if not self.request.parallel_tool_calls and len(calls) > 1:
                    raise CompatibilityError('Quick 回复包含不允许的并行调用')
                converted = []
                for call in calls:
                    if not isinstance(call,dict):
                        raise CompatibilityError('Quick 工具调用结构无效')
                    name = call.get('name')
                    if 'input' in call and 'arguments' not in call:
                        arguments = call.get('input')
                    elif 'arguments' in call:
                        arguments = call.get('arguments')
                    else:
                        arguments = {}
                    if not isinstance(name,str) or name not in self.functions or (self.selected and name != self.selected):
                        raise CompatibilityError('Quick 请求了未声明或未选中的函数')
                    if not isinstance(arguments,dict):
                        raise CompatibilityError('Quick 工具参数必须为 JSON 对象')
                    check_instance(arguments, self.functions[name].get('parameters', {'type':'object'}))
                    converted.append({'id':'call_'+uuid.uuid4().hex, 'type':'function',
                        'function':{'name':name,'arguments':json.dumps(arguments,ensure_ascii=False)}})
                message = {'role':'assistant','content':None, 'tool_calls':converted}
                finish = 'tool_calls'
                if self.request.functions:
                    if len(converted) != 1:
                        raise CompatibilityError('旧版 functions 接口只允许一个调用')
                    message = {'role':'assistant','content':None,'function_call':converted[0]['function']}
                    finish = 'function_call'
                return message, finish
            if self.choice == 'required' or self.selected:
                raise CompatibilityError('Quick 未返回必需的工具调用')
            reply = value.get('text') if value.get('text') is not None else value.get('content')
            if self.format['type'] != 'text' and isinstance(reply, dict):
                reply = json.dumps(reply, ensure_ascii=False)
            if not isinstance(reply,str):
                raise CompatibilityError('Quick 适配回复缺少 content')
            self.check_refusal(reply)
            message['content'] = reply
            if self.format['type'] != 'text':
                try:
                    value = json.loads(message['content'])
                except ValueError:
                    raise CompatibilityError('Quick content 不是有效 JSON') from None
        if self.format['type'] == 'json_schema':
            check_instance(value, self.format['json_schema']['schema'])
        return message, finish
