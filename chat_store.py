"""Saved conversations, one private JSON file each, next to the gallery data.

A small companion file holds the title and preview, so listing conversations
does not read attached images and documents.
"""
import json
import re
import secrets
import threading
import time
from pathlib import Path

from studio_core import private_write, state_directory

MAX_CHATS = 500
MAX_MESSAGES = 400
ROLES = ('user', 'assistant', 'error')
FIELDS = {'content': str, 'reasoning': str, 'meta': str, 'images': list, 'files': list}


def _title(messages):
    for message in messages:
        if message['role'] != 'user':
            continue
        text = ' '.join(message.get('content', '').split())
        if not text and message.get('files'):
            text = str(message['files'][0].get('name', ''))
        if text:
            return text[:40]
    return ''


def _clean(messages):
    if not isinstance(messages, list) or len(messages) > MAX_MESSAGES:
        raise ValueError('对话内容无效。')
    result = []
    for message in messages:
        if not isinstance(message, dict) or message.get('role') not in ROLES:
            raise ValueError('对话内容无效。')
        entry = {'role': message['role'], 'content': ''}
        for key, kind in FIELDS.items():
            if isinstance(message.get(key), kind) and message[key]:
                entry[key] = message[key]
        if 'files' in entry:
            entry['files'] = [{key: item[key] for key in ('name', 'text', 'chars', 'pages', 'sheets', 'truncated') if key in item}
                              for item in entry['files'] if isinstance(item, dict) and isinstance(item.get('text'), str)]
        if 'images' in entry:
            entry['images'] = [url for url in entry['images'] if isinstance(url, str) and url.startswith('data:image/')]
        result.append(entry)
    return result


class ChatStore:
    lock = threading.RLock()  # requests build their own store over the same files

    def __init__(self, directory=None):
        self.directory = Path(directory) if directory else state_directory() / 'chats'

    def _path(self, chat_id, suffix='.json'):
        if not isinstance(chat_id, str) or not re.fullmatch(r'[a-f0-9]{32}', chat_id):
            raise ValueError('对话 ID 无效。')
        return self.directory / (chat_id + suffix)

    def get(self, chat_id):
        with self.lock:
            try:
                return json.loads(self._path(chat_id).read_text(encoding='utf-8'))
            except FileNotFoundError:
                raise KeyError(chat_id) from None

    def _write(self, chat):
        summary = {key: chat.get(key) for key in ('id', 'title', 'created', 'updated', 'model', 'pinned')}
        last = next((m for m in reversed(chat['messages']) if m['role'] != 'error' and m.get('content')), None)
        text = re.sub(r'(?s)<think>.*?(</think>|$)', '', last['content']) if last else ''
        # Markdown signs only add noise to a one-line preview.
        text = re.sub(r'(?m)^\s*(#{1,6}|>|[-*+]|\|?[-:| ]+\|)\s+|[*`|]+', ' ', text[:2000])
        summary['preview'] = ' '.join(text.split())[:100]
        private_write(self._path(chat['id']), json.dumps(chat, ensure_ascii=False).encode('utf-8'))
        private_write(self._path(chat['id'], '.meta'), json.dumps(summary, ensure_ascii=False).encode('utf-8'))
        return summary

    def save(self, body):
        """Create or replace a conversation; fields that are left out keep their value."""
        with self.lock:
            chat_id = body.get('id')
            now = time.time()
            if chat_id is None:
                if len(self._summaries()) >= MAX_CHATS:
                    raise ValueError('已保存 %d 个对话，请先删除一些。' % MAX_CHATS)
                chat = {'id': secrets.token_hex(16), 'created': now, 'title': '', 'messages': [], 'pinned': False}
            else:
                chat = self.get(chat_id)
            if 'messages' in body:
                chat['messages'] = _clean(body['messages'])
                chat['updated'] = now
            for key, limit in (('title', 80), ('model', 200), ('system', 20000)):
                if isinstance(body.get(key), str):
                    chat[key] = body[key].strip()[:limit]
            if type(body.get('pinned')) is bool:
                chat['pinned'] = body['pinned']
            chat.setdefault('updated', now)
            if not chat.get('title'):
                chat['title'] = _title(chat['messages'])
            return self._write(chat)

    def add_reply(self, chat_id, reply):
        """Store the answer to the last question, unless the page already did."""
        with self.lock:
            chat = self.get(chat_id)
            if not chat['messages'] or chat['messages'][-1]['role'] != 'user':
                return False
            chat['messages'] += _clean(reply if isinstance(reply, list) else [reply])
            chat['updated'] = time.time()
            self._write(chat)
            return True

    def delete(self, chat_id):
        with self.lock:
            path = self._path(chat_id)
            if not path.is_file():
                raise KeyError(chat_id)
            self._path(chat_id, '.meta').unlink(missing_ok=True)
            path.unlink()

    def _summaries(self):
        items = []
        for path in self.directory.glob('*.meta'):
            try:
                items.append(json.loads(path.read_text(encoding='utf-8')))
            except (OSError, ValueError):
                continue
        return items

    def list(self, query=''):
        with self.lock:
            items = self._summaries()
            words = query.lower().split()
            if words:
                items = [item for item in items if self._matches(item, words)]
            items.sort(key=lambda item: (not item.get('pinned'), -(item.get('updated') or 0)))
            return items

    def _matches(self, item, words):
        text = (item.get('title') or '').lower()
        if all(word in text for word in words):
            return True
        try:
            chat = self.get(item['id'])
        except (KeyError, ValueError, OSError):
            return False
        text += '\n' + '\n'.join(message.get('content', '') for message in chat['messages']).lower()
        return all(word in text for word in words)
