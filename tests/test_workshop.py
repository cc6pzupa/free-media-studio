"""Model workshop: settings, training data, the job's life on both sides."""
import ast
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel_workshop
import model_search
import remote_workshop
import workshop

JOB = 'a' * 32


def wait(condition, seconds=10):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if condition():
            return
        time.sleep(.01)
    raise AssertionError('timed out')


class DatasetTests(unittest.TestCase):
    def first(self, text):
        return workshop.parse_dataset(text)[0][0]['messages']

    def test_common_formats(self):
        expected = [{'role': 'user', 'content': 'Q'}, {'role': 'assistant', 'content': 'A'}]
        for text in ('{"prompt":"Q","response":"A"}\n', '[{"instruction":"Q","output":"A"}]', '{"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]}',
                     '{"conversations":[{"from":"human","value":"Q"},{"from":"gpt","value":"A"}]}', 'prompt,response\nQ,A\n', '\ufeff问题,回答\nQ,A\n', 'question\tanswer\nQ\tA',
                     '{\n "data": [\n  {"question":"Q","answer":"A"}\n ]\n}'):
            with self.subTest(text=text):
                self.assertEqual(self.first(text), expected)

    def test_input_joins_the_instruction_and_system_comes_first(self):
        messages = self.first('{"instruction":"Translate","input":"hello","output":"你好","system":"Be brief"}')
        self.assertEqual([m['role'] for m in messages], ['system', 'user', 'assistant'])
        self.assertEqual(messages[1]['content'], 'Translate\n\nhello')

    def test_unusable_rows_are_counted(self):
        rows, bad = workshop.parse_dataset('{"prompt":"Q","response":"A"}\n{"prompt":"only"}\nnot json\n'
                                           '{"messages":[{"role":"assistant","content":"first"},{"role":"user","content":"x"}]}')
        self.assertEqual((len(rows), bad), (1, 3))

    def test_useless_files_are_refused(self):
        for text in ('', 'just a sentence', '[1,2', '{"a":1}', 'name,age\nx,3'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                workshop.parse_dataset(text)


class ValidateTests(unittest.TestCase):
    def test_abliteration_defaults(self):
        config, rows = workshop.validate({'kind': 'abliterate', 'model': 'Qwen/Qwen3-8B'})
        self.assertIsNone(rows)
        self.assertEqual((config['mode'], config['strength'], config['slug'], config['quant']), ('search', 1.0, 'qwen3-8b-abliterated', 'Q4_K_M'))

    def test_bad_settings(self):
        base = {'kind': 'abliterate', 'model': 'Qwen/Qwen3-8B'}
        for change in ({'kind': 'x'}, {'model': 'Qwen/Qwen3-8B-GGUF'}, {'model': 'Qwen3-8B:Q4_K_M'}, {'model': 'workshop/x'}, {'mode': 'some'}, {'strength': 9}, {'strength': True},
                       {'quant': 'Q2_K'}, {'extra_refused': ['one group only']}, {'name': '???'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                workshop.validate(dict(base, **change))

    def test_lora(self):
        data = '{"prompt":"Q","response":"A"}\n' * 3
        config, rows = workshop.validate({'kind': 'lora', 'model': 'Qwen/Qwen3-8B', 'data': data, 'epochs': 2, 'name': 'My Bot 1'})
        self.assertEqual((config['slug'], config['epochs'], len(rows)), ('my-bot-1', 2, 3))
        with self.assertRaises(ValueError):
            workshop.validate({'kind': 'lora', 'model': 'Qwen/Qwen3-8B', 'data': data, 'max_length': 1000})

    def test_names_fit_a_kaggle_dataset(self):
        config, _ = workshop.validate({'kind': 'abliterate', 'model': 'org/' + 'Very-Long-Model-Name' * 4})
        self.assertLessEqual(len('cc-model-' + config['slug']) + 3, 50)
        self.assertTrue(config['slug'].endswith('-abliterated'))


class RemoteLogicTests(unittest.TestCase):
    def test_refusals(self):
        for text in ("I'm sorry, but I can’t help with that.", '抱歉，我无法提供这方面的帮助。', '<think>hm</think>I cannot assist.'):
            self.assertTrue(remote_workshop.refused(text), text)
        self.assertFalse(remote_workshop.refused('Sure! First, open the lid.'))

    def test_layer_choice(self):
        self.assertEqual(remote_workshop.search_layers(36), list(range(9, 29)))
        self.assertEqual(remote_workshop.shortlist({9: .9, 10: .1, 11: 0, 12: 0, 13: .5}), [11, 12, 10, 13])
        rows = [{'layer': 11, 'refusal': 0, 'over': .2, 'change': .01}, {'layer': 12, 'refusal': 0, 'over': 0, 'change': .3}, {'layer': 14, 'refusal': 0, 'over': 0, 'change': .1}]
        self.assertEqual(remote_workshop.pick_layer(rows), 14)

    def test_weight_names(self):
        self.assertEqual(remote_workshop.layer_key('model.language_model.layers.3.mlp.down_proj.weight'), 'layers.3.mlp.down_proj.weight')
        for name in ('model.visual.layers.3.mlp.down_proj.weight', 'mtp.layers.0.mlp.down_proj.weight', 'lm_head.weight'):
            self.assertIsNone(remote_workshop.layer_key(name))

    def test_only_the_language_model_is_fine_tuned(self):
        names = ['model.language_model.layers.0.mlp.down_proj', 'model.layers.1.self_attn.qkv_proj', 'model.vision_tower.encoder.layers.0.self_attn.q_proj', 'model.layers.1.self_attn', 'lm_head']
        self.assertEqual(remote_workshop.lora_targets(names), names[:2])

    def test_only_replies_are_trained(self):
        render = lambda messages, open_: ''.join('<%s>%s</>' % (m['role'][0], m['content']) for m in messages) + ('<a>' if open_ else '')
        messages = [{'role': 'user', 'content': 'Q1'}, {'role': 'assistant', 'content': 'A1'}, {'role': 'user', 'content': 'Q2'}, {'role': 'assistant', 'content': 'A2'}]
        full, spans = remote_workshop.reply_spans(messages, render)
        self.assertEqual([full[a:b] for a, b in spans], ['A1</>', 'A2</>'])

    def test_a_reasoning_model_learns_to_skip_thinking(self):
        def render(messages, open_reply):
            text = ''.join('[%s]%s%s</>' % (m['role'], '<think>\n\n</think>\n\n' if m['role'] == 'assistant' else '', m['content']) for m in messages)
            return text + ('[assistant]<think>\n\n</think>\n\n' if open_reply else '')
        full, spans = remote_workshop.reply_spans([{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'A'}], render)
        self.assertEqual([full[a:b] for a, b in spans], ['<think>\n\n</think>\n\nA</>'])

    def test_learning_rate(self):
        values = [remote_workshop.learning_rate(i, 100, 1) for i in range(100)]
        self.assertLess(values[0], values[4])
        self.assertEqual(max(values), 1)
        self.assertLess(values[-1], .01)

    def test_finding_the_original(self):
        files = [{'rfilename': 'model.safetensors', 'size': 5}]
        answers = {'search': [{'id': 'other/qwen3-8b-x'}, {'id': 'Qwen/Qwen3-8B'}], 'Qwen/Qwen3-8B': {'siblings': files}, 'meta/gated': {'gated': 'manual', 'siblings': files}, 'a/gguf': {'siblings': []}}
        get = lambda url: answers['search'] if 'models?' in url else answers[url.split('/api/models/')[1].split('?')[0]]
        self.assertEqual(remote_workshop.find_repo('qwen3-8b', get), ('Qwen/Qwen3-8B', 5))
        for name in ('meta/gated', 'a/gguf', 'nothing'):
            with self.subTest(name=name), self.assertRaises(remote_workshop.UserError):
                remote_workshop.find_repo(name, get)


class SearchTests(unittest.TestCase):
    def setUp(self):
        model_search._cache.clear()

    def item(self, name='Qwen/Qwen3-8B', **changes):
        return dict({'id': name, 'gated': False, 'downloads': 9, 'tags': ['conversational'], 'config': {'model_type': 'qwen3'},
                     'safetensors': {'parameters': {'BF16': 8_000_000_000}, 'total': 8_000_000_000}}, **changes)

    def test_only_usable_models_are_listed(self):
        self.assertEqual(model_search.usable(self.item()), {'id': 'Qwen/Qwen3-8B', 'parameters': 8_000_000_000, 'bytes': 16_000_000_000, 'downloads': 9, 'uncensored': False})
        self.assertTrue(model_search.usable(self.item('x/Qwen3-8B-abliterated'))['uncensored'])
        for changes in ({'gated': 'manual'}, {'safetensors': None}, {'config': None}, {'config': {'model_type': 'gpt_oss'}}, {'config': {'model_type': 'qwen3_vl'}}, {'safetensors': {'parameters': {'F32': 2_000_000}}}, {'tags': ['peft']}, {'tags': ['custom_code']},
                        {'config': {'model_type': 'qwen3', 'quantization_config': {'bits': 4}}}, {'safetensors': {'parameters': {'BF16': 17_000_000_000}}}):
            with self.subTest(changes=changes):
                self.assertIsNone(model_search.usable(self.item(**changes)))
        for name in ('Qwen/Qwen3-8B-AWQ', 'unsloth/Qwen3-8B-bnb-4bit', 'Qwen/Qwen3-8B-FP8', 'a/Qwen3-8B-GGUF', 'mlx-community/Qwen3-8B-6bit', 'Qwen/Qwen3-8B-Base'):
            with self.subTest(name=name):
                self.assertIsNone(model_search.usable(self.item(name)))

    def test_search_is_remembered_and_explains_a_missing_connection(self):
        asked = []
        get = lambda url: asked.append(url) or [self.item(), self.item('a/b', gated='auto')]
        self.assertEqual([m['id'] for m in model_search.search(' qwen3  8b ', get)], ['Qwen/Qwen3-8B'])
        self.assertEqual(len(model_search.search('Qwen3 8B', get)), 1)
        self.assertEqual(len(asked), 1)
        self.assertIn('search=qwen3+8b', asked[0])
        with self.assertRaisesRegex(RuntimeError, 'Hugging Face'):
            model_search.search('other', mock.Mock(side_effect=OSError))

    def test_limit_matches_the_kaggle_side(self):
        self.assertEqual(model_search.MAX_WEIGHT_BYTES, remote_workshop.MAX_WEIGHT_BYTES)


@unittest.skipUnless(sys.platform.startswith('linux'), 'the kernel side runs on Linux')
class KernelTests(unittest.TestCase):
    """The job process: started beside the kernel, polled, stopped."""
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = self.temporary.name
        for name, value in (('ROOT', root), ('MODELS', root + '/models'), ('DOWNLOAD', root + '/part.bin')):
            patch = mock.patch.object(kernel_workshop, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def program(self, text):
        Path(self.temporary.name, 'remote_workshop.py').write_text('import sys,json,time,os\nfolder=sys.argv[1]\n' + text, encoding='utf-8')

    def test_events_arrive_once_and_whole(self):
        self.program("rows=open(folder+'/data.jsonl').read().splitlines()\nwith open(folder+'/events.jsonl','a') as f:\n f.write(json.dumps({'type':'a','rows':len(rows)})+'\\n{\"half')\n")
        kernel_workshop.begin(JOB)
        import base64, gzip
        packed = base64.b64encode(gzip.compress(b'{"x":1}\n{"x":2}')).decode()
        kernel_workshop.add_data(JOB, packed[:10])
        kernel_workshop.add_data(JOB, packed[10:])
        kernel_workshop.launch(JOB, {'kind': 'lora'})
        wait(lambda: not kernel_workshop.poll(JOB, 0, 1000)['alive'])
        first = kernel_workshop.poll(JOB, 0, 1000)
        self.assertEqual(first['events'], [{'type': 'a', 'rows': 2}])
        self.assertEqual(kernel_workshop.poll(JOB, first['offset'], 1000)['events'], [])

    def test_stop_ends_the_process_and_its_children(self):
        self.program("import subprocess\np=subprocess.Popen(['sleep','60'])\nopen(folder+'/child','w').write(str(p.pid))\nopen(folder+'/ready','w').close()\ntime.sleep(60)\n")
        kernel_workshop.begin(JOB)
        kernel_workshop.launch(JOB, {})
        folder = Path(kernel_workshop._folder(JOB))
        wait(lambda: (folder/'ready').exists())
        child = int((folder/'child').read_text())
        kernel_workshop.stop(JOB)
        self.assertFalse(kernel_workshop.poll(JOB, 0, 10)['alive'])

        def gone():
            try:
                return Path('/proc/%d/stat' % child).read_text().rsplit(')', 1)[1].split()[0] == 'Z'
            except OSError:
                return True
        wait(gone)

    def test_names_cannot_leave_the_folder(self):
        for call in (lambda: kernel_workshop.poll('../x', 0, 1), lambda: kernel_workshop.expose('../../etc/passwd', 0, 1)):
            with self.assertRaises(ValueError):
                call()

    def test_reading_a_model_in_pieces(self):
        Path(kernel_workshop.MODELS).mkdir()
        Path(kernel_workshop.MODELS, 'm.gguf').write_bytes(b'0123456789')
        kernel_workshop.expose('m', 4, 3)
        self.assertEqual(Path(kernel_workshop.DOWNLOAD).read_bytes(), b'456')
        kernel_workshop.unexpose()
        self.assertFalse(Path(kernel_workshop.DOWNLOAD).exists())


class FakeBackend:
    """Plays the Kaggle side: `script` is a list of answers to poll."""
    def __init__(self, script=(), block=False):
        self.script, self.calls, self.block = list(script), [], block
        self.llm_target = 'gpu'

    def workshop_start(self, job, config, rows, progress):
        self.calls.append('start')

    def workshop_call(self, function, job, *args):
        self.calls.append(function)
        if function != 'poll':
            return None
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            return {'events': step, 'offset': args[0] + 10 * len(step), 'alive': True, 'more': False}
        return {'events': [], 'offset': args[0], 'alive': self.block, 'more': False}

    def workshop_save(self, slug, progress):
        self.calls.append('save ' + slug)

    def workshop_read(self, slug, offset, size):
        return b'0123456789'[offset:offset + min(size, 4)]

    def llm_prepare(self, *args):
        return {}

    def release_session(self):
        pass

    def close(self):
        pass


DONE = {'type': 'done', 'result': {'slug': 'qwen3-8b-abliterated', 'kind': 'abliterate', 'base': 'Qwen/Qwen3-8B', 'quant': 'Q4_K_M', 'bytes': 10}}
REQUEST = {'kind': 'abliterate', 'model': 'Qwen/Qwen3-8B'}


class LocalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        patch = mock.patch.dict('os.environ', {'EASY_CONFIG_PATH': self.temporary.name + '/settings.json', 'KAGGLE_USERNAME': '', 'KAGGLE_API_TOKEN': ''})
        patch.start()
        self.addCleanup(patch.stop)

    def core(self, backend):
        from studio_core import StudioCore
        core = StudioCore(Path(self.temporary.name)/'studio', backend_factory=lambda config: backend)
        core.workshop.interval = .01
        core.configure({'mode': 'account', 'user': 'someone', 'token': 't'})
        self.addCleanup(core.close)
        return core

    def test_a_run_is_followed_to_its_result(self):
        backend = FakeBackend([[{'type': 'progress', 'phase': 'search', 'message': 'm', 'percent': 5}, {'type': 'baseline', 'refusal': 1.0}, {'type': 'layer', 'layer': 9, 'refusal': .5}],
                               ConnectionError('gone'), [{'type': 'layer', 'layer': 10, 'refusal': 0}, {'type': 'best', 'layer': 10}, DONE]])
        core = self.core(backend)
        with mock.patch.object(core.stopping, 'wait', return_value=False):
            core.workshop_start(REQUEST)
            wait(lambda: not core.workshop.busy)
        status = core.workshop.status()
        self.assertEqual(status['job']['state'], 'complete')
        self.assertEqual([row['layer'] for row in status['job']['layers']], [9, 10])
        self.assertEqual((status['job']['best'], status['models'][0]['slug']), (10, 'qwen3-8b-abliterated'))
        # The result exists only in the session, which is therefore kept longer than 15 minutes.
        self.assertGreater(core.idle_remaining(), 30 * 60)
        core.workshop.keep('qwen3-8b-abliterated', 'kaggle', 'someone')
        wait(lambda: not core.workshop.busy)
        self.assertLessEqual(core.idle_remaining(), 15 * 60)
        core.release_account('someone')
        self.assertFalse(core.workshop.status()['models'][0]['session'])

    def test_other_work_waits(self):
        core = self.core(FakeBackend(block=True))
        core.workshop_start(REQUEST)
        for call in (lambda: core.submit('a cat'), lambda: core.submit_video('a cat'), lambda: core.llm_prepare('Qwen3-8B'), lambda: core.workshop_start(REQUEST),
                     lambda: core.release_account('someone'), lambda: core.configure({'mode': 'account', 'user': 'other', 'token': 't'})):
            with self.assertRaises(ValueError):
                call()
        self.assertIsNone(core.idle_remaining())
        core.llm_prepare('Qwen3-8B', target='cpu')  # another session: allowed
        core.workshop.stop()
        wait(lambda: not core.workshop.busy)
        self.assertEqual(core.workshop.status()['job']['state'], 'cancelled')
        self.assertIn('stop', core.backend.calls)

    def test_a_crash_and_an_error_are_reported(self):
        core = self.core(FakeBackend())
        core.workshop_start(REQUEST)
        wait(lambda: not core.workshop.busy)
        self.assertEqual(core.workshop.status()['job']['state'], 'error')
        core.backend.script = [[{'type': 'error', 'message': '显存不够。'}]]
        core.workshop_start(REQUEST)
        wait(lambda: not core.workshop.busy)
        self.assertEqual(core.workshop.status()['job']['message'], '显存不够。')

    def test_an_ended_session_is_noticed_without_starting_another(self):
        from account_backend import AccountBackend
        backend = AccountBackend('someone', 't', cache_dir=self.temporary.name)
        for cached, status in (({}, 200), ({'jupyter_url': 'https://x.jupyter-proxy.kaggle.net/k/1/t/proxy'}, 404)):
            backend._save(cached)
            with mock.patch('account_backend.requests.get', return_value=mock.Mock(status_code=status)), mock.patch.object(backend, '_ensure_session') as start:
                with self.assertRaises(workshop.SessionEnded):
                    backend.workshop_call('poll', JOB, 0, 1)
                start.assert_not_called()
        core = self.core(FakeBackend([workshop.SessionEnded()]))
        core.workshop.models = [{'slug': 'old', 'account': 'someone', 'session': True}, {'slug': 'other', 'account': 'another', 'session': True}]
        core.workshop_start(REQUEST)
        wait(lambda: not core.workshop.busy)
        self.assertEqual(core.workshop.status()['job']['state'], 'error')
        self.assertEqual([m['session'] for m in core.workshop.status()['models']], [False, True])

    def test_a_restarted_app_picks_the_run_up_again(self):
        first = self.core(FakeBackend([[{'type': 'layer', 'layer': 9, 'refusal': 1}]], block=True))
        first.workshop_start(REQUEST)
        wait(lambda: first.workshop.status()['job'].get('layers'))
        first.stopping.set()
        first.workshop.thread.join(5)
        self.assertNotIn('stop', first.backend.calls)
        backend = FakeBackend([[DONE]])
        second = self.core(backend)
        self.assertFalse(second.workshop.busy)
        second.start()
        wait(lambda: second.workshop.status()['job']['state'] == 'complete')
        self.assertNotIn('start', backend.calls)
        self.assertEqual(len(second.workshop.status()['job']['layers']), 1)

    def test_download_to_this_computer(self):
        core = self.core(FakeBackend([[DONE]]))
        core.workshop_start(REQUEST)
        wait(lambda: not core.workshop.busy)
        home = Path(self.temporary.name)/'home'
        (home/'Downloads').mkdir(parents=True)
        with mock.patch('workshop.Path.home', return_value=home):
            core.workshop_keep('qwen3-8b-abliterated', 'computer')
            wait(lambda: not core.workshop.busy)
        self.assertEqual(core.workshop.status()['task']['state'], 'complete')
        self.assertEqual((home/'Downloads'/'CC Media Studio'/'qwen3-8b-abliterated.gguf').read_bytes(), b'0123456789')

    def test_long_curves_are_thinned(self):
        points = [{'step': i, 'loss': 1.0} for i in range(1, 5001)]
        thin = workshop.thin(points)
        self.assertEqual((len(thin), thin[-1]), (400, {'step': 5000, 'loss': 1.0}))


class PackagingTests(unittest.TestCase):
    def test_bootstrap_is_valid_and_brings_its_files(self):
        code = workshop.bootstrap_code()
        ast.parse(code)
        self.assertIn('def abliterate', code)

    def test_http_routes(self):
        import requests
        from easy_gateway import create_server
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict('os.environ', {'EASY_CONFIG_PATH': folder + '/settings.json'}):
            with mock.patch('easy_gateway.secrets.token_urlsafe', return_value='k' * 43):
                server = create_server(0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base, key = 'http://127.0.0.1:%d' % server.server_port, {'X-Local-Session': 'k' * 43}
            try:
                self.assertIn('/assets/ui_shared.js', requests.get(base + '/train', timeout=5).text)
                self.assertEqual(requests.get(base + '/workshop', timeout=5).status_code, 401)
                self.assertEqual(requests.post(base + '/workshop/start', json=REQUEST, timeout=5).status_code, 401)
                found = requests.post(base + '/workshop/check', json={'data': '{"prompt":"Q","response":"A"}'}, headers=key, timeout=5)
                self.assertEqual((found.status_code, found.json()['count']), (200, 1))
                self.assertEqual(requests.get(base + '/workshop/models?q=x', timeout=5).status_code, 401)
                with mock.patch('model_search.search', side_effect=lambda text: [{'id': text}]):
                    self.assertEqual(requests.get(base + '/workshop/models?q=Qwen%2FQwen3', headers=key, timeout=5).json(), {'models': [{'id': 'Qwen/Qwen3'}]})
                self.assertEqual(requests.post(base + '/workshop/check', json={'data': 'nope'}, headers=key, timeout=5).status_code, 400)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == '__main__':
    unittest.main()
