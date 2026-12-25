"""Exercise the observer with isolated files, a synthetic server and a fake Orca transport."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from src.ops import worklist_analysis as local
from src.ops import worklist_evidence as probe
from src.ops import worklist_origin as history
from src.proj import PATH

__all__ = []


def _member(key: str) -> probe.Member:
    return probe.Member(status='completed', record='success', reason='verified', revision='revision' + key,
                        run='run' + key, model='model' + key, fingerprint='fp' + key, build='build' + key,
                        finished=12, report='report', stamp=[1, 2], dates=[1, 2])


class ObserverTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'ledger.json'
        self.session = str(uuid4())
        self.group = probe.Group(commit='commit', revision='revision', content='content',
                                 members={'a': _member('a'), 'b': _member('b')})
        self.snap = probe.Snapshot(host='fake', time=10, errors=[], files={'list': self.group}, summary={'n': 2})
        self.place = dict(orcaSessionId=self.session, kind='chat', state='done', hostId='local',
                          agent='codex', title='same', worktreeId='test::' + str(PATH.main))
        self.entries = []
        self.places = [self.place]
        self.sends: list[tuple] = []
        self.receipt = {'ok': True, 'result': {'status': 'accepted', 'receipt': {
            'requestId': 'same-request', 'orcaSessionId': self.session, 'delivery': 'admitted_submitted'}}}
        self.enterContext(patch.dict(os.environ, ORCA_AGENT_SESSION_ID=self.session))
        self.enterContext(patch.object(local, 'local_revision', return_value=('revision', 'content')))
        self.enterContext(patch.object(local, '_orca', side_effect=self.orca))
        self.snapshot = self.enterContext(patch.object(local, '_snapshot', side_effect=self.server))
        self.enterContext(patch.object(local.Logger, 'stdout'))
        self.group['members']['a']['finished'] = 8
        self.group['members']['b']['finished'] = 9
        self.run_cli('init')
        self.snap['time'] = 15

    def server(self, name=''):
        return deepcopy(self.snap)

    def orca(self, command, target, *args):
        if command == 'launch':
            self.assertEqual(target, '--agent')
            self.assertEqual(args[:5], ('codex', '--surface', 'chat', '--worktree', f'path:{PATH.main}'))
            persisted = self.state()['deliveries']
            self.assertEqual(len(persisted), len(self.sends) + 1)
            self.assertEqual([d['prompt'] for d in persisted.values() if d['status'] == 'uncertain'], [args[6]])
            self.sends.append(args)
            self.entries.append(dict(role='user', text=args[6]))
            return {'ok': True, 'result': {'operationId': 'launch-id', 'outcome': {
                'kind': 'structured', 'sessionId': self.session, 'handle': 'structworker_test'},
                'prompt': {'outcome': 'journaled'}}}
        if command == 'wait':
            self.assertEqual(target, 'same-request')
            return {'result': {'status': 'done', 'outcome': 'success'}}
        self.assertEqual(target, 'orca_session_id:' + self.session)
        if command == 'read':
            return {'result': {**self.place, 'entries': self.entries}}
        if command == 'show':
            return {'result': {**self.place, 'places': self.places}}
        self.assertEqual(command, 'send')
        self.assertEqual(len(self.state()['deliveries']), 1)
        self.sends.append(args)
        return self.receipt

    def state(self) -> local.Ledger:
        return json.loads(self.path.read_text())

    def run_cli(self, command='tick', key=''):
        local._run(command, key, self.path)

    def bind(self):
        self.run_cli('bind', 'list')
        self.entries.append(dict(role='assistant', text=self.state()['bindings']['list']['token']))

    def finish(self):
        self.group['members']['b'] = _member('new')
        self.group['members']['b']['revision'] = 'revisionb'

    def test_no_backfill_bind_after_success_and_duplicate(self):
        self.bind()
        self.run_cli()
        self.assertFalse(self.sends)
        with self.assertRaises(ValueError):
            self.run_cli('init')
        self.run_cli('unbind', 'list')
        self.finish()
        self.run_cli()
        self.assertIn('No binding', self.state()['reasons']['list'])
        self.bind()
        with self.assertRaises(ValueError):
            self.bind()
        self.run_cli('scan')
        self.assertFalse(self.sends)
        self.run_cli()
        key = next(iter(self.state()['deliveries']))
        self.run_cli('verify', key)
        self.assertIn('verify ' + key, self.sends[0][0])
        self.run_cli()
        self.assertEqual(self.state()['deliveries'][key]['status'], 'turn:success')
        self.run_cli('unbind', 'list')
        self.bind()
        self.run_cli()
        self.assertEqual(len(self.sends), 1)

    def test_incomplete_ambiguous_or_superseded(self):
        self.finish()
        self.bind()
        rows = self.group['members']
        for field, value in [('status', 'waiting'), ('record', 'paused'), ('record', 'stopped'),
                             ('record', 'failed'), ('reason', 'fit only'),
                             ('fingerprint', 'replacement')]:
            with self.subTest(field=field, value=value):
                with patch.dict(rows['a'], {field: value}):
                    self.run_cli()
                    self.assertFalse(self.sends)
        self.snap['errors'] = ['duplicate']
        self.run_cli()
        self.snap['errors'] = []
        self.group['revision'] = 'new'
        self.run_cli()
        self.assertFalse(self.sends)

    def test_removed_empty_or_replaced_cannot_reactivate(self):
        self.finish()
        for target, new in [(self.snap['files'], {}), (self.group['members'], {}),
                            (self.group['members']['a'], dict(_member('a'), revision='different'))]:
            self.bind()
            with patch.dict(target, new, clear=True):
                self.run_cli()
            self.run_cli()
            self.assertTrue(self.state()['bindings']['list']['invalid'])
            self.assertFalse(self.sends)
            self.run_cli('unbind', 'list')

    def test_no_challenge_in_diagnostics(self):
        self.bind()
        self.finish()
        self.run_cli()
        ledger = self.state()
        status = json.dumps(local._status(ledger, ''))
        self.assertNotIn(self.session, status)
        self.assertNotIn(ledger['bindings']['list']['token'], status)

    def test_chat_turn_starts_during_preflight(self):
        self.bind()
        self.finish()

        def change(name=''):
            if name:
                self.place['state'] = 'working'
            return self.server()

        self.snapshot.side_effect = change
        self.run_cli()
        self.assertIn('busy', self.state()['reasons']['list'])
        self.assertFalse(self.sends)
        self.place['state'] = 'done'
        self.snapshot.side_effect = self.server
        self.run_cli()
        self.assertEqual(len(self.sends), 1)

    def test_clear_renamed_busy_wrong_host(self):
        self.finish()
        self.bind()
        for change in [dict(state='working'), dict(state=None), dict(hostId='remote'), dict(kind='terminal'),
                       dict(worktreeId='other::' + str(PATH.main)), dict(orcaSessionId=str(uuid4()))]:
            with patch.dict(self.place, change):
                self.run_cli()
                self.assertFalse(self.sends)
        self.entries[0]['role'] = 'user'
        self.run_cli()
        self.entries.clear()
        self.run_cli()
        self.assertFalse(self.sends)

    def test_lost_ack_only_replay_original_request(self):
        self.finish()
        self.bind()
        self.receipt = {'ok': False, 'error': {'data': {'orchestrationRequestId': 'same-request'}}}
        self.run_cli()
        self.run_cli()
        key = next(iter(self.state()['deliveries']))
        self.assertEqual(len(self.sends), 1)
        self.run_cli('retry', key)
        self.assertEqual(self.sends[1], (*self.sends[0], '--retry-request', 'same-request'))

    def test_crash_during_send(self):
        self.finish()
        self.bind()
        with patch.object(local, '_send', side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                self.run_cli()
        self.run_cli()
        key = next(iter(self.state()['deliveries']))
        with self.assertRaises(ValueError):
            self.run_cli('retry', key)
        self.assertFalse(self.sends)

    def test_preflight_change_and_verify_replacement(self):
        self.finish()
        self.bind()
        altered = self.server()
        altered['files']['list']['members']['a']['stamp'] = [2, 3]
        self.snapshot.side_effect = [self.server(), altered]
        self.run_cli()
        self.assertFalse(self.sends)
        self.snapshot.side_effect = self.server
        self.run_cli()
        key = next(iter(self.state()['deliveries']))
        self.group['members']['a']['stamp'] = [3, 4]
        with self.assertRaises(ValueError):
            self.run_cli('verify', key)

    def test_draft_pins_once(self):
        self.snap['files'].clear()
        self.bind()
        self.finish()
        self.snap['files']['list'] = self.group
        self.run_cli()
        self.assertEqual(len(self.sends), 1)

    def test_origin_marker_private_once(self):
        with patch.dict(os.environ, CODEX_THREAD_ID='provider'):
            self.run_cli('origin', 'list')
        token = next(iter(self.state().get('issued', {})))
        self.assertNotIn(self.session, token)
        self.group.update(sha='hash', origin=token)
        self.run_cli('scan')
        binding = self.state()['bindings']['list']
        self.assertEqual(binding.get('thread'), 'provider')
        self.assertEqual(binding['session'], self.session)
        self.group.update(commit='other', revision='other')
        self.finish()
        self.run_cli()
        self.assertIn('reused', self.state()['reasons']['list'])
        self.assertFalse(self.sends)

    def test_closed_chat_wakes_only_on_exact_identity(self):
        self.group.update(sha='hash')
        self.places = []
        author = history.Origin(session=self.session, workspace=self.place['worktreeId'],
                                thread='provider', evidence='commit 01234567')
        with patch.object(local, 'discover', return_value=author) as lookup:
            self.run_cli('scan')
            self.finish()
            with patch.object(local, 'check_thread', side_effect=ValueError('changed')):
                self.run_cli()
            self.assertFalse(self.sends)
            with patch.object(local, 'check_thread') as check:
                self.run_cli()
                self.assertEqual(check.call_count, 2)
            self.assertEqual(lookup.call_count, 1)
        key = next(iter(self.state()['deliveries']))
        self.assertEqual(self.state()['deliveries'][key].get('tab'), 'closed')
        self.assertEqual(self.state()['deliveries'][key]['status'], 'accepted')
        self.places = [self.place]
        self.run_cli()
        self.assertEqual(self.state()['deliveries'][key].get('tab'), 'reopened')
        self.assertEqual(len(self.sends), 1)
        self.assertIn('verify ' + key, self.sends[0][0])

    def test_none_launch_once_and_verify_only_launched_session(self):
        self.group.update(sha='hash', origin='none')
        self.run_cli()
        self.assertFalse(self.sends)
        self.finish()
        self.run_cli()
        self.run_cli()
        key = next(iter(self.state()['deliveries']))
        self.assertEqual(len(self.sends), 1)
        self.assertEqual(self.state()['deliveries'][key]['status'], 'launched')
        self.run_cli('verify', key)
        with patch.dict(os.environ, ORCA_AGENT_SESSION_ID=str(uuid4())), self.assertRaises(ValueError):
            self.run_cli('verify', key)
        self.entries.clear()
        with self.assertRaises(ValueError):
            self.run_cli('verify', key)

    def test_none_lost_launch_replays_only_same_operation(self):
        self.group.update(sha='hash', origin='none')
        self.finish()
        with patch.object(local, '_orca', return_value={'ok': False, 'error': {'operationId': 'op'}}) as launch:
            self.run_cli()
            self.run_cli()
            launch.assert_called_once()
            args = launch.call_args.args
            self.assertEqual(args[0], 'launch')
            key = next(iter(self.state()['deliveries']))
            self.assertEqual(self.state()['deliveries'][key]['status'], 'uncertain')
            self.run_cli('retry', key)
            launch.assert_called_with(*args, '--retry-launch', 'op')
            self.assertEqual(self.state()['deliveries'][key]['request'], 'op')

    def test_main_opt_out_survives_poll(self):
        self.group.update(sha='hash')
        self.snap['files'] = {'main': self.group}
        self.finish()
        self.run_cli('unbind', 'main')
        self.run_cli()
        self.assertFalse(self.sends)
        self.run_cli('enable', 'main')
        self.run_cli()
        self.assertEqual(len(self.sends), 1)
        self.assertEqual(self.state()['bindings']['main']['session'], '')
        self.group['members']['b']['run'] = 'later'
        self.group['members']['b']['fingerprint'] = 'different'
        self.session = str(uuid4())
        self.run_cli()
        self.run_cli()
        self.assertEqual(len(self.sends), 2)
        self.assertEqual(len({d.get('launched') for d in self.state()['deliveries'].values()}), 2)

    def test_index_failure_never_becomes_none(self):
        self.group['sha'] = 'hash'
        self.finish()
        with patch.object(local, 'discover', side_effect=ValueError('unavailable')):
            self.run_cli()
        self.assertIn('pending', self.state()['reasons']['list'])
        self.assertFalse(self.sends)

    def test_ambiguous_chat_never_sends(self):
        self.bind()
        self.finish()
        self.places.append(self.place)
        self.run_cli()
        self.assertFalse(self.sends)


class HistoryTest(TestCase):
    def test_exact_creation_not_later_status_or_multiple_authors(self):
        info = dict(timestamp='2026-01-01T00:00:01Z', snippet='已将新 worklist 加入 worklists/list.yaml 提交号 [[12345678]]')
        hit = dict(sessionId='thread', structuredSession=dict(sessionId='chat', workspaceId='w::' + str(PATH.main)),
                   evidence=info)
        sha = '12345678' * 5
        with (patch.object(history, '_index'), patch.object(history, '_commits', return_value=[(sha, 1767225600)]),
              patch.object(history, '_hits', return_value=[hit]) as lookup):
            self.assertEqual(history.discover('list', sha, 'hash')['session'], 'chat')
            lookup.return_value = [hit, dict(hit, sessionId='other')]
            with self.assertRaisesRegex(ValueError, 'Multiple'):
                history.discover('list', sha, 'hash')
            lookup.return_value = [hit]
            with patch.dict(info, timestamp='2026-01-02T00:00:01Z'):
                self.assertEqual(history.discover('list', sha, 'hash')['session'], '')
            with patch.dict(info, snippet='当前部署版本 [[12345678]]'):
                self.assertEqual(history.discover('list', sha, 'hash')['session'], '')
                with patch.object(history.time, 'time', return_value=1767225610), self.assertRaises(ValueError):
                    history.discover('list', sha, 'hash')

    def test_clear_replaces_provider_thread(self):
        text = 'abcdef' * 10
        hit = dict(sessionId='thread', structuredSession=dict(sessionId='chat', workspaceId='w'),
                   evidence=dict(snippet=text))
        entries = [dict(role='assistant', text=text)]
        with patch.object(history, '_index'), patch.object(history, '_hits', return_value=[hit]):
            history.check_thread('chat', 'w', 'thread', entries)
            with self.assertRaises(ValueError):
                history.check_thread('chat', 'w', 'previous', entries)


class RunEvidenceTest(TestCase):
    def test_formal_fit_and_test(self):
        date = '2026-01-01T00:00:00+00:00'
        saved = dict(model_path='path', updated_at=date)
        run = dict(run_id='current', status='success', requested=dict(schedule_name='a'), schedule_source={'sha': 1},
                   short_test=False, stages=['data', 'fit', 'test'], git={'head': 'git'}, model_path='path',
                   started_at=date, finished_at=date)
        fit = dict(run_id='current', resumed=False, status='success', operation='schedule', date_range=[1, 2],
                   git_head='git', started_at=date, finished_at=date)
        test = fit.copy()
        props = dict(initial_training=fit, last_test=test, build={'created_at': date})

        def check():
            probe._check_run(run, 'a', {'sha': 1}, saved, props)

        check()
        with patch.dict(props, {'resume_training': {'run_id': 'next', 'finished_at': '2026-02-01T00:00:00+00:00'}}):
            with self.assertRaisesRegex(ValueError, 'newer fit'):
                check()
        for target, change in [(test, dict(run_id='old')), (fit, dict(run_id='old')), (fit, dict(resumed=True)),
                               (test, dict(operation='model_update')), (test, dict(status='failed')),
                               (test, dict(date_range=[])), (run, dict(stages=['fit'])), (run, dict(short_test=True)),
                               (run, dict(schedule_source={})), (run, dict(model_path='other'))]:
            with patch.dict(target, change), self.assertRaises(ValueError):
                check()
        props['initial_training'] = dict(run_id='old', status='failed', completed_by='current')
        props['resume_training'] = dict(fit, resumed=True)
        check()
        props['initial_training']['completed_by'] = 'other'
        with self.assertRaises(ValueError):
            check()
