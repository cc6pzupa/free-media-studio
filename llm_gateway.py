"""Language-model routes of the local GUI server.

GUI (page session key):  GET /llm/status, POST /llm/prepare, /llm/chat, /llm/stop
OpenAI-compatible (local API key):  GET /v1/models, POST /v1/chat/completions

Requests are forwarded to the shared local worker, which runs the model on
the Kaggle session. A /v1 request naming a model that is not loaded loads it
first, so a tool only needs the base URL, the key and a model name.
"""
import json
import time

from media_inputs import MAX_REQUEST_BYTES
from studio_client import LlmError, StudioClient, StudioHTTPError

# Names that mean "whatever is loaded" rather than a Hugging Face model.
LOADED_ALIASES = ('', 'default', 'kaggle', 'loaded', 'current')


# Work that goes on after its page was closed or left: the last progress of a
# model being loaded, and the answers being written, by conversation.
PREPARING = {}
REPLIES = {}


class _Reply:
    """Collects a streamed answer and saves it to its conversation at the end."""
    def __init__(self, chat_id):
        self.chat_id = chat_id
        self.started = time.monotonic()
        self.first = None
        self.tokens = 0
        self.state = {'content': '', 'reasoning': ''}
        if chat_id:
            REPLIES[chat_id] = self.state

    def add(self, event):
        if event.get('type') != 'chunk':
            return
        chunk = event['chunk']
        self.tokens = (chunk.get('usage') or {}).get('completion_tokens') or self.tokens
        for choice in chunk.get('choices') or []:
            delta = choice.get('delta') or {}
            text, thought = delta.get('content') or '', delta.get('reasoning') or delta.get('reasoning_content') or ''
            if text or thought:
                self.first = self.first or time.monotonic()
                self.state['content'] += text
                self.state['reasoning'] += thought

    def finish(self, error=None):
        if not self.chat_id:
            return
        messages = []
        if self.state['content'] or self.state['reasoning']:
            seconds = time.monotonic() - (self.first or self.started)
            meta = '%d tok · %.1f tok/s' % (self.tokens, self.tokens / seconds) if self.tokens and seconds > 0 else ''
            messages.append(dict(self.state, role='assistant', meta=meta))
        if error:
            messages.append({'role': 'error', 'content': error})
        try:
            if messages:
                from chat_store import ChatStore
                ChatStore().add_reply(self.chat_id, messages)
        except (KeyError, ValueError, OSError):
            pass  # the conversation was deleted meanwhile
        finally:
            REPLIES.pop(self.chat_id, None)


def _read_json(handler, limit):
    length = int(handler.headers.get('Content-Length', '0'))
    if not 0 < length <= limit:
        raise ValueError('请求过大或为空。')
    body = json.loads(handler.rfile.read(length))
    if not isinstance(body, dict):
        raise ValueError('请求必须为 JSON 对象。')
    return body


def _start_stream(handler, kind):
    handler.send_response(200)
    handler.send_header('Content-Type', kind)
    handler.send_header('Cache-Control', 'no-store')
    handler.send_header('X-Content-Type-Options', 'nosniff')
    handler.end_headers()
    gone = []

    def write(text):
        if gone:
            return
        try:
            handler.wfile.write(text.encode('utf-8'))
            handler.wfile.flush()
        except OSError:
            gone.append(True)
    return write


def _openai_error(handler, status, message, kind='invalid_request_error'):
    return handler.send(status, {'error': {'message': message, 'type': kind}})


def loaded_name(status):
    model = (status or {}).get('model') or {}
    return model.get('name')


# Coding tools (OpenCode, Aider, Continue) send long system prompts and files:
# a model loaded for an API request gets the largest context.
API_CONTEXT = 32768


def _ensure_model(client, requested, on_event=None):
    """Load the requested model unless it (or nothing in particular) is asked for."""
    status = client.llm_status()
    if status.get('restart_required'):
        raise LlmError('请重启本机后台以启用语言模型。')
    current = loaded_name(status)
    wanted = (requested or '').strip()
    if wanted.lower() in LOADED_ALIASES or wanted in (current, (status.get('model') or {}).get('tag')):
        if not current:
            raise LlmError('还没有加载语言模型。请在请求的 model 中填写模型名，例如 Qwen3-8B，或先在聊天页选择模型。')
        return current
    client.llm_prepare(wanted, API_CONTEXT, on_event=on_event or (lambda event: None))
    return wanted


def _base_url(handler):
    return 'http://127.0.0.1:%d/v1' % handler.server.server_port


def handle_get(handler, path, ui_ok, api_ok, api_key=None, remembered=None):
    """Return True when the request was a language-model route."""
    if path == '/harness':
        if not ui_ok():
            handler.send(401, {'error': {'message': '访问密钥无效'}})
            return True
        import harness
        client = StudioClient(allow_job_inheritance=True)
        try:
            model = loaded_name(client.llm_status())
        except RuntimeError:
            model = None
        finally:
            client.close()
        handler.send(200, {'tools': harness.discover(), 'base_url': _base_url(handler), 'model': model,
                           'remembered': bool(remembered and remembered())})
        return True
    if path == '/llm/status':
        if not ui_ok():
            handler.send(401, {'error': {'message': '访问密钥无效'}})
            return True
        client = StudioClient(allow_job_inheritance=True)
        try:
            handler.send(200, dict(client.llm_status(), preparing=PREPARING.get('model')))
        except RuntimeError as error:
            handler.send(503, {'error': {'message': str(error)}})
        finally:
            client.close()
        return True
    if path == '/v1/models':
        if not api_ok():
            _openai_error(handler, 401, 'Invalid API key', 'authentication_error')
            return True
        client = StudioClient(allow_job_inheritance=True)
        try:
            name = loaded_name(client.llm_status())
            models = [{'id': name, 'object': 'model', 'created': int(time.time()), 'owned_by': 'kaggle'}] if name else []
            handler.send(200, {'object': 'list', 'data': models})
        except RuntimeError as error:
            _openai_error(handler, 503, str(error), 'server_error')
        finally:
            client.close()
        return True
    return False


def handle_post(handler, path, ui_ok, api_ok, api_key=None, remembered=None):
    if path in ('/harness/configure', '/harness/install', '/harness/launch'):
        if not ui_ok():
            handler.send(401, {'error': {'message': '访问密钥无效'}})
            return True
        import harness
        try:
            body = _read_json(handler, 1024)
            tool = body.get('id')
            if path == '/harness/configure':
                return handler.send(200, harness.configure(tool, _base_url(handler), api_key(), body.get('model'))) or True
            if path == '/harness/launch':
                if tool != 'open-webui':
                    raise ValueError('这个工具不能从这里启动。')
                return handler.send(200, harness.launch_open_webui(_base_url(handler), api_key())) or True
            harness.install_command(tool)  # refuse before streaming starts
        except (ValueError, TypeError) as error:
            handler.send(400, {'error': {'message': str(error) if isinstance(error, ValueError) else '请求格式有误。'}})
            return True
        except OSError:
            handler.send(500, {'error': {'message': '无法写入该工具的配置文件。'}})
            return True
        write = _start_stream(handler, 'application/x-ndjson; charset=utf-8')
        emit = lambda event: write(json.dumps(event, ensure_ascii=False) + '\n')
        try:
            emit(dict(harness.install(tool, lambda event: emit(dict(event, type='output'))), type='done'))
        except (RuntimeError, OSError, ValueError) as error:
            emit({'type': 'error', 'message': str(error) if isinstance(error, (RuntimeError, ValueError)) else '无法运行安装命令。'})
        return True
    if path == '/llm/stop':
        if not ui_ok():
            handler.send(401, {'error': {'message': '访问密钥无效'}})
            return True
        client = StudioClient(allow_job_inheritance=True)
        try:
            handler.send(200, client.llm_stop())
        except StudioHTTPError as error:
            handler.send(error.status_code, {'error': {'message': str(error)}})
        except RuntimeError as error:
            handler.send(503, {'error': {'message': str(error)}})
        finally:
            client.close()
        return True
    if path in ('/llm/prepare', '/llm/chat'):
        if not ui_ok():
            handler.send(401, {'error': {'message': '访问密钥无效'}})
            return True
        try:
            body = _read_json(handler, MAX_REQUEST_BYTES if path == '/llm/chat' else 4096)
        except (ValueError, TypeError):
            handler.send(400, {'error': {'message': '请求格式有误。'}})
            return True
        write = _start_stream(handler, 'application/x-ndjson; charset=utf-8')
        emit = lambda event: write(json.dumps(event, ensure_ascii=False) + '\n')
        client = StudioClient(allow_job_inheritance=True)
        try:
            if path == '/llm/prepare':
                state = PREPARING['model'] = {'name': body.get('name'), 'event': {}}

                def on_progress(event):
                    state['event'] = event.get('event') or {}
                    emit(event)
                try:
                    model = client.llm_prepare(body.get('name'), body.get('context', 8192), body.get('choice'), on_progress, body.get('target', 'gpu'))
                finally:
                    if PREPARING.get('model') is state:
                        PREPARING.pop('model')
                emit({'type': 'done', 'model': model})
            else:
                chat_id = body.pop('chat_id', None)
                reply = _Reply(chat_id if isinstance(chat_id, str) else None)

                def on_chunk(event):
                    reply.add(event)
                    emit(event)
                problem = None
                try:
                    final = client.llm_chat(body, on_chunk)
                except (LlmError, StudioHTTPError, RuntimeError) as error:
                    problem = str(error)
                    raise
                finally:
                    # Saved before the page hears the end: it may be gone already.
                    reply.finish(problem)
                emit(final)
        except (LlmError, StudioHTTPError, RuntimeError) as error:
            emit({'type': 'error', 'message': str(error)})
        finally:
            client.close()
        return True
    if path == '/v1/chat/completions':
        if not api_ok():
            _openai_error(handler, 401, 'Invalid API key', 'authentication_error')
            return True
        try:
            body = _read_json(handler, MAX_REQUEST_BYTES)
        except (ValueError, TypeError):
            _openai_error(handler, 400, 'Invalid JSON body')
            return True
        _openai_chat(handler, body)
        return True
    return False


def _openai_chat(handler, body):
    client = StudioClient(allow_job_inheritance=True)
    stream = bool(body.get('stream'))
    created = int(time.time())
    try:
        if stream:
            write = _start_stream(handler, 'text/event-stream; charset=utf-8')
            # SSE comments keep the connection open while a model downloads.
            name = _ensure_model(client, body.get('model'), lambda event: write(': preparing\n\n'))

            def on_event(event):
                if event.get('type') == 'chunk':
                    chunk = dict(event['chunk'], model=name)
                    write('data: ' + json.dumps(chunk, ensure_ascii=False) + '\n\n')
            try:
                client.llm_chat(body, on_event)
            except (LlmError, StudioHTTPError, RuntimeError) as error:
                write('data: ' + json.dumps({'error': {'message': str(error), 'type': 'server_error'}}, ensure_ascii=False) + '\n\n')
            write('data: [DONE]\n\n')
            return
        name = _ensure_model(client, body.get('model'))
        content, reasoning, finish, usage, ident = [], [], None, None, None
        calls = {}  # tool calls arrive in pieces keyed by index

        def collect(event):
            nonlocal finish, usage, ident
            if event.get('type') != 'chunk':
                return
            chunk = event['chunk']
            ident = ident or chunk.get('id')
            usage = chunk.get('usage') or usage
            for choice in chunk.get('choices') or []:
                delta = choice.get('delta') or {}
                content.append(delta.get('content') or '')
                reasoning.append(delta.get('reasoning') or delta.get('reasoning_content') or '')
                for piece in delta.get('tool_calls') or []:
                    call = calls.setdefault(piece.get('index', len(calls)), {'id': None, 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                    call['id'] = piece.get('id') or call['id']
                    function = piece.get('function') or {}
                    call['function']['name'] += function.get('name') or ''
                    call['function']['arguments'] += function.get('arguments') or ''
                finish = choice.get('finish_reason') or finish
        client.llm_chat(body, collect)
        message = {'role': 'assistant', 'content': ''.join(content)}
        if calls:
            message['tool_calls'] = [dict(call, id=call['id'] or 'call_%d' % index) for index, call in sorted(calls.items())]
            finish = finish if finish in ('tool_calls', 'stop') else 'tool_calls'
        if ''.join(reasoning):
            message['reasoning_content'] = ''.join(reasoning)
        handler.send(200, {'id': ident or 'chatcmpl-kaggle', 'object': 'chat.completion', 'created': created, 'model': name,
                           'choices': [{'index': 0, 'message': message, 'finish_reason': finish or 'stop'}],
                           **({'usage': usage} if usage else {})})
    except StudioHTTPError as error:
        _openai_error(handler, error.status_code if 400 <= error.status_code < 500 else 502, str(error))
    except LlmError as error:
        _openai_error(handler, 400 if '请' in str(error) or 'model' in str(error) else 502, str(error), 'invalid_request_error')
    except RuntimeError as error:
        _openai_error(handler, 503, str(error), 'server_error')
    finally:
        client.close()
