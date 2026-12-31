"""Page routes shared by the whole GUI: assets, activity, conversations, files.

GET  /assets/<name>       styles and scripts used by every page
GET  /activity            the running job, for the progress pill on every page
GET  /chats, /chats/<id>  saved conversations
POST /chats, /chats/<id>/delete
GET  /workshop            the model workshop's job and finished models
GET  /workshop/computer   this computer's hardware and the models on it
POST /workshop/folder     look at a model folder; without a path, ask with the system's dialog
GET  /workshop/models     original models on Hugging Face the workshop can use
POST /workshop/<action>   start, stop, keep, forget, unupload; check looks at training data
POST /files/extract       text of an attached document (raw body, X-File-Name)
"""
import json
import re
import socket
import time
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from chat_store import ChatStore
from media_inputs import MAX_REQUEST_BYTES
from studio_client import StudioClient, StudioHTTPError

ASSETS = {'ui_shared.css': 'text/css; charset=utf-8', 'ui_shared.js': 'text/javascript; charset=utf-8'}
FINISHED = ('complete', 'error', 'cancelled', 'interrupted')


def activity(watch=()):
    """What is running now, and how the watched jobs ended. Never starts the worker."""
    result = {'pending': 0, 'active': None, 'watched': {}, 'llm_busy': False, 'workshop': None}
    client = StudioClient(autostart=False, allow_job_inheritance=True)
    try:
        status = client.status()
        result['pending'] = status.get('pending_jobs') or 0
        ids = list(watch)
        if status.get('active_job_id'):
            job = client.get_job(status['active_job_id'])
            result['active'] = {key: job.get(key) for key in
                                ('job_id', 'media_type', 'state', 'phase', 'message', 'percent', 'step', 'steps')}
        for job_id in ids:
            try:
                job = client.get_job(job_id)
                result['watched'][job_id] = {'state': job['state'], 'media_type': job.get('media_type')}
            except StudioHTTPError as error:
                if error.status_code == 404:
                    result['watched'][job_id] = {'state': 'missing', 'media_type': None}
        result['llm_busy'] = bool(client.llm_status().get('busy'))
        job = client.workshop()['job']
        if job:
            result['workshop'] = {key: job.get(key) for key in ('id', 'state', 'message', 'percent')}
            result['workshop']['kind'] = job['config']['kind']
    except (RuntimeError, ValueError, KeyError):
        pass  # no worker yet, or it is restarting: nothing to show
    finally:
        client.close()
    return result


def _workshop(handler, ui_ok, call):
    if not ui_ok():
        return handler.send(401, {'error': {'message': '访问密钥无效'}})
    client = StudioClient(allow_job_inheritance=True)
    try:
        handler.send(200, call(client))
    except StudioHTTPError as error:
        handler.send(error.status_code, {'error': {'message': str(error)}})
    except RuntimeError as error:
        handler.send(503, {'error': {'message': str(error)}})
    except (ValueError, TypeError) as error:
        plain = isinstance(error, ValueError) and not isinstance(error, (json.JSONDecodeError, UnicodeError))
        handler.send(400, {'error': {'message': str(error) if plain else '请求格式有误。'}})
    finally:
        client.close()


def handle_get(handler, path, ui_ok):
    """Return True when the request was one of these routes."""
    if path.startswith('/assets/'):
        name = path[8:]
        if name not in ASSETS:
            handler.send(404, {'error': {'message': '地址不存在'}})
        else:
            handler.send(200, Path(__file__).with_name(name).read_bytes(), ASSETS[name])
        return True
    if path == '/workshop':
        _workshop(handler, ui_ok, lambda client: client.workshop())
        return True
    if path == '/workshop/computer':
        if not ui_ok():
            handler.send(401, {'error': {'message': '访问密钥无效'}})
            return True
        import local_workshop
        from studio_core import state_directory
        handler.send(200, dict(local_workshop.hardware(), models=local_workshop.installed(state_directory() / 'workshop')))
        return True
    if path == '/workshop/models':
        if not ui_ok():
            handler.send(401, {'error': {'message': '访问密钥无效'}})
            return True
        import model_search
        try:
            handler.send(200, {'models': model_search.search(parse_qs(urlsplit(handler.path).query).get('q', [''])[0])})
        except RuntimeError as error:
            handler.send(503, {'error': {'message': str(error)}})
        return True
    if path != '/activity' and path != '/chats' and not path.startswith('/chats/'):
        return False
    if not ui_ok():
        handler.send(401, {'error': {'message': '访问密钥无效'}})
        return True
    query = parse_qs(urlsplit(handler.path).query)
    if path == '/activity':
        watch = [item for item in query.get('watch', [''])[0].split(',') if re.fullmatch(r'[a-f0-9]{32}', item)][:32]
        handler.send(200, activity(watch))
        return True
    try:
        if path == '/chats':
            handler.send(200, {'chats': ChatStore().list(query.get('q', [''])[0][:200])})
        else:
            import llm_gateway
            chat = ChatStore().get(path[7:])
            handler.send(200, dict(chat, replying=llm_gateway.REPLIES.get(chat['id'])))
    except (KeyError, ValueError):
        handler.send(404, {'error': {'message': '对话不存在。'}})
    except OSError:
        handler.send(500, {'error': {'message': '无法读取已保存的对话。'}})
    return True


def linger(handler):
    """Read what is left of a request that was answered early (no key, too large).

    Closing with unread data makes Windows, and for large bodies any system, abort the
    connection: the page would report a lost connection instead of the answer."""
    if handler.command != 'POST':
        return
    try:
        handler.wfile.flush()
        handler.connection.shutdown(socket.SHUT_WR)
        handler.connection.settimeout(1)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and handler.connection.recv(1 << 16):
            pass
    except (OSError, ValueError):
        pass


def _body(handler, limit):
    length = int(handler.headers.get('Content-Length', '0'))
    if not 0 < length <= limit:
        raise ValueError('内容过大或为空。')
    return handler.rfile.read(length)


def handle_post(handler, path, ui_ok):
    action = re.fullmatch(r'/workshop/(check|folder|start|stop|keep|forget|unupload)', path)
    if action:
        def call(client):
            body = json.loads(_body(handler, MAX_REQUEST_BYTES))
            if not isinstance(body, dict):
                raise ValueError('请求必须为 JSON 对象。')
            if action.group(1) == 'check':
                import workshop
                return workshop.dataset_summary(body.get('data'))
            if action.group(1) == 'folder':
                import local_workshop
                chosen = body.get('path') or local_workshop.choose_folder('选择模型文件夹 / Choose the model folder')
                if chosen is None:
                    raise ValueError('这台电脑打不开选择窗口，请把文件夹路径粘贴到输入框。')
                return {'model': local_workshop.folder_info(chosen) if chosen else None}
            return client.workshop(action.group(1), body)
        _workshop(handler, ui_ok, call)
        return True
    delete = re.fullmatch(r'/chats/([a-f0-9]{32})/delete', path)
    if path not in ('/chats', '/files/extract') and not delete:
        return False
    if not ui_ok():
        handler.send(401, {'error': {'message': '访问密钥无效'}})
        return True
    try:
        if path == '/files/extract':
            import documents
            raw = _body(handler, documents.MAX_FILE_BYTES)
            handler.send(200, documents.extract(unquote(handler.headers.get('X-File-Name', '')), raw))
        elif delete:
            ChatStore().delete(delete.group(1))
            handler.send(200, {'ok': True})
        else:
            body = json.loads(_body(handler, MAX_REQUEST_BYTES))
            if not isinstance(body, dict):
                raise ValueError('请求必须为 JSON 对象。')
            handler.send(200, ChatStore().save(body))
    except KeyError:
        handler.send(404, {'error': {'message': '对话不存在。'}})
    except (ValueError, TypeError) as error:
        # json errors carry a position, not a message for users.
        plain = isinstance(error, ValueError) and not isinstance(error, (json.JSONDecodeError, UnicodeError))
        handler.send(400, {'error': {'message': str(error) if plain else '请求格式有误。'}})
    except OSError:
        handler.send(500, {'error': {'message': '无法写入本机数据，请检查磁盘空间和权限。'}})
    return True
