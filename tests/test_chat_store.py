"""Conversations saved on this device."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat_store import ChatStore

ASK = [{'role': 'user', 'content': '  帮我  写一首诗 '}]


class Chats(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = ChatStore(temp.name)

    def test_title_comes_from_the_first_question_and_survives_later_saves(self):
        chat = self.store.save({'messages': ASK})
        self.assertEqual(chat['title'], '帮我 写一首诗')
        self.store.save({'id': chat['id'], 'title': '诗'})
        self.store.save({'id': chat['id'], 'messages': ASK + [{'role': 'assistant', 'content': 'ok'}]})
        self.assertEqual(self.store.get(chat['id'])['title'], '诗')
        self.assertEqual(len(self.store.get(chat['id'])['messages']), 2)

    def test_search_reads_messages_and_pinned_chats_come_first(self):
        first = self.store.save({'messages': [{'role': 'user', 'content': 'alpha'}, {'role': 'assistant', 'content': '<think>x</think>Paris is nice'}]})
        second = self.store.save({'messages': [{'role': 'user', 'content': 'beta'}]})
        self.assertEqual([c['id'] for c in self.store.list('PARIS')], [first['id']])
        self.assertEqual(self.store.list('nothing here'), [])
        self.store.save({'id': first['id'], 'pinned': True})
        self.store.save({'id': second['id'], 'messages': [{'role': 'user', 'content': 'beta 2'}]})
        listed = self.store.list()
        self.assertEqual(listed[0]['id'], first['id'])
        self.assertEqual(listed[0]['preview'], 'Paris is nice')

    def test_a_reply_is_added_once(self):
        chat = self.store.save({'messages': ASK})
        self.assertTrue(self.store.add_reply(chat['id'], {'role': 'assistant', 'content': 'a'}))
        self.assertFalse(self.store.add_reply(chat['id'], {'role': 'assistant', 'content': 'a'}))
        self.assertEqual(len(self.store.get(chat['id'])['messages']), 2)

    def test_delete_and_invalid_ids(self):
        chat = self.store.save({'messages': ASK})
        self.store.delete(chat['id'])
        self.assertEqual(self.store.list(), [])
        with self.assertRaises(KeyError):
            self.store.get(chat['id'])
        for bad in ('../../etc/passwd', '', None, 'A' * 32):
            with self.assertRaises(ValueError):
                self.store.get(bad)

    def test_unknown_roles_and_remote_images_are_refused(self):
        with self.assertRaises(ValueError):
            self.store.save({'messages': [{'role': 'system', 'content': 'x'}]})
        chat = self.store.save({'messages': [{'role': 'user', 'content': 'x', 'images': ['https://evil/x.png', 'data:image/png;base64,AA==']}]})
        self.assertEqual(self.store.get(chat['id'])['messages'][0]['images'], ['data:image/png;base64,AA=='])


if __name__ == '__main__':
    unittest.main()
