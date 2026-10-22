#!/usr/bin/env python3
"""Verify a frozen solver launched by a profiler without trusting its PGID.

Only the verified solver itself receives a pidfd. Unknown telemetry PIDs and
intermediate ancestors are never signalled. Linux pidfd support is mandatory.
Run ``python profile_process_ownership.py --self-test`` for CPU-only mocks.
"""
import hashlib
import os
from pathlib import Path
import re
import select
import signal
import time


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class ProfileProcessOwnership:
    def __init__(self, exe, expected_sha):
        self._require_pidfd()
        self.exe = str(Path(exe).resolve(strict=True))
        self.expected_sha = expected_sha.lower()
        if not re.fullmatch(r'[0-9a-f]{64}', self.expected_sha):
            raise ValueError('expected solver SHA-256 must contain 64 hex digits')
        if _sha256(self.exe) != self.expected_sha:
            raise ValueError('frozen solver SHA-256 mismatch')
        self.uid = os.getuid()
        self._handles = {}  # PID -> (pidfd, immutable identity, proof)
        self._launchers = {}  # PID -> starttime, pinned by the first proof
        self._closed = False

    @staticmethod
    def _require_pidfd():
        if not (hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal')
                and hasattr(select, 'poll')):
            raise RuntimeError('Linux pidfd_open/pidfd_send_signal/poll are required')

    @staticmethod
    def _snapshot(pid):
        directory = Path('/proc') / str(pid)
        fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
        if len(fields) < 20 or fields[0] in ('Z', 'X', 'x'):
            raise ValueError('missing or exited process stat')
        status = (directory / 'status').read_text()
        match = re.search(r'^Uid:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$', status, re.M)
        if not match:
            raise ValueError('missing process UID record')
        return dict(pid=pid, ppid=int(fields[1]), starttime=int(fields[19]),
                    uids=tuple(map(int, match.groups())))

    def _executable_proof(self, pid):
        path = '/proc/{}/exe'.format(pid)
        # A deleted/replaced executable must not match its original pathname.
        name = os.readlink(path)
        if name != self.exe:
            raise ValueError('solver executable path mismatch')
        digest = _sha256(path)
        if digest != self.expected_sha or os.readlink(path) != name:
            raise ValueError('solver executable hash or identity mismatch')
        return dict(executable=name, executable_sha256=digest)

    @staticmethod
    def _open_pidfd(pid):
        return os.pidfd_open(pid, 0)

    @staticmethod
    def _close_pidfd(fd):
        os.close(fd)

    @staticmethod
    def _pidfd_pid(fd):
        text = Path('/proc/self/fdinfo/{}'.format(fd)).read_text()
        match = re.search(r'^Pid:\s+(-?\d+)\s*$', text, re.M)
        if not match:
            raise ValueError('pidfd has no process identity')
        return int(match[1])

    @staticmethod
    def _alive(fd):
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        events = poller.poll(0)
        if any(flags & select.POLLNVAL for _, flags in events):
            raise ValueError('invalid pidfd')
        return not events

    @staticmethod
    def _send(fd, signum):
        signal.pidfd_send_signal(fd, signum, None, 0)

    def check(self, pid, launcher):
        """Return a JSON-safe ownership proof, or None on any failed check."""
        fd = None
        keep = False
        try:
            pid = int(pid)
            anchor = int(launcher.pid)
            if self._closed or pid <= 0 or anchor <= 0 or pid == anchor:
                return None
            if launcher.poll() is not None:
                return None
            saved = self._handles.get(pid)
            if saved:
                fd = saved[0]
                keep = True
                if not self._alive(fd) or self._pidfd_pid(fd) != pid:
                    return None
            else:
                fd = self._open_pidfd(pid)
            # Pin first, then prove this same live process. If a PID was reused
            # after pidfd_open, its old fd becomes readable/Pid=-1 and fails.
            if self._pidfd_pid(fd) != pid or not self._alive(fd):
                return None
            chain = []
            seen = set()
            current = pid
            for _ in range(128):
                if current <= 0 or current in seen:
                    return None
                seen.add(current)
                state = self._snapshot(current)
                if state['uids'] != (self.uid,) * 4:
                    return None
                chain.append(state)
                if current == anchor:
                    break
                current = state['ppid']
            else:
                return None
            starttime = chain[-1]['starttime']
            if self._launchers.get(anchor, starttime) != starttime:
                return None
            if saved and saved[1] != chain[0]['starttime']:
                return None
            executable = self._executable_proof(pid)
            # Every PPid edge and starttime must survive executable hashing.
            if any(self._snapshot(item['pid']) != item for item in chain):
                return None
            if (launcher.poll() is not None or self._pidfd_pid(fd) != pid
                    or not self._alive(fd)):
                return None
            self._send(fd, 0)  # Recheck signal permission without sending one.
            proof = dict(kind='frozen_solver_descendant_pidfd', pid=pid,
                         launcher_pid=anchor, uid=self.uid,
                         starttime=chain[0]['starttime'], pidfd=fd,
                         ancestry=[dict(pid=item['pid'], ppid=item['ppid'],
                                        starttime=item['starttime']) for item in chain],
                         **executable)
            self._launchers[anchor] = starttime
            self._handles[pid] = (fd, chain[0]['starttime'], proof)
            keep = True
            return proof
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            return None
        finally:
            if fd is not None and not keep:
                self._close_pidfd(fd)

    @staticmethod
    def _terminal_snapshot(pid):
        directory = Path('/proc') / str(pid)
        try:
            fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
            status = (directory / 'status').read_text()
        except FileNotFoundError:
            if not directory.exists():
                return None
            raise ValueError('partial process identity while checking termination')
        match = re.search(r'^Uid:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$', status, re.M)
        if len(fields) < 20 or not match:
            raise ValueError('missing terminal process identity')
        return dict(pid=pid, state=fields[0], starttime=int(fields[19]),
                    uids=list(map(int, match.groups())))

    def terminal_identity(self, pid):
        """Certify termination of an already pinned identity, never a new PID.

        A readable pidfd is required even when /proc disappeared. A remaining
        zombie must retain the verified starttime and all four UID values;
        a live/reused PID is rejected. No process is signalled here.
        """
        try:
            pid = int(pid)
            saved = self._handles.get(pid)
            if self._closed or not saved:
                return None
            fd, starttime, proof = saved
            if self._alive(fd):
                return None
            fd_pids = [self._pidfd_pid(fd)]
            states = [self._terminal_snapshot(pid), self._terminal_snapshot(pid)]
            fd_pids.append(self._pidfd_pid(fd))
            if self._alive(fd) or any(value not in (pid, -1) for value in fd_pids):
                return None
            if states[0] is None and states[1] is not None:
                return None  # A disappeared identity cannot reappear.
            for state in states:
                if state is not None and (state['pid'] != pid or state['state'] not in ('Z','X','x')
                        or state['starttime'] != starttime or state['uids'] != [self.uid]*4):
                    return None
            return dict(kind='verified_pidfd_terminal_identity', pid=pid, pidfd=fd,
                        starttime=starttime, uid=self.uid, launcher_pid=proof['launcher_pid'],
                        executable=proof['executable'], executable_sha256=proof['executable_sha256'],
                        pidfd_terminated=True, pidfd_pids=fd_pids, process_observations=states,
                        current_process_absent=states[-1] is None)
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            return None

    def cleanup(self):
        """Drain verified solver handles only; return evidence to the runner."""
        result = dict(terminated_pids=[], issues=[])
        self._closed = True
        pending = []
        try:
            for pid, (fd, _, _) in self._handles.items():
                try:
                    if self._alive(fd):
                        result['terminated_pids'].append(pid)
                        self._send(fd, signal.SIGTERM)
                        pending.append((pid, fd))
                except ProcessLookupError:
                    pass
                except (OSError, ValueError) as error:
                    result['issues'].append('pid {} TERM: {}'.format(pid, error))
            deadline = time.monotonic() + 2.0
            while pending and time.monotonic() < deadline:
                pending = [(pid, fd) for pid, fd in pending if self._alive(fd)]
                if pending:
                    time.sleep(0.05)
            for pid, fd in pending:
                try:
                    self._send(fd, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except (OSError, ValueError) as error:
                    result['issues'].append('pid {} KILL: {}'.format(pid, error))
            deadline = time.monotonic() + 2.0
            while pending and time.monotonic() < deadline:
                pending = [(pid, fd) for pid, fd in pending if self._alive(fd)]
                if pending:
                    time.sleep(0.05)
            for pid, _ in pending:
                result['issues'].append('verified pid {} still alive after cleanup'.format(pid))
        except (OSError, ValueError) as error:
            result['issues'].append('pidfd cleanup: '+str(error))
        finally:
            for pid, (fd, _, _) in self._handles.items():
                try:
                    self._close_pidfd(fd)
                except OSError as error:
                    result['issues'].append('pid {} close: {}'.format(pid, error))
            self._handles.clear()
        return result


def _self_test():
    import tempfile
    import unittest
    from unittest.mock import Mock, patch

    class OwnershipTests(unittest.TestCase):
        def setUp(self):
            self.temp = tempfile.TemporaryDirectory()
            self.addCleanup(self.temp.cleanup)
            exe = Path(self.temp.name) / 'frozen-solver'
            exe.write_bytes(b'CPU-only fixture')
            with patch.object(ProfileProcessOwnership, '_require_pidfd'), \
                    patch.object(os, 'getuid', return_value=42, create=True):
                self.owner = ProfileProcessOwnership(exe, _sha256(exe))
            self.launcher = Mock(pid=100)
            self.launcher.poll.return_value = None
            self.states = {pid:dict(pid=pid, ppid=ppid, starttime=pid*10,
                                   uids=(42,)*4) for pid,ppid in [(300,200),(200,100),(100,1)]}
            self.owner._snapshot = Mock(side_effect=lambda pid: dict(self.states[pid]))
            self.owner._executable_proof = Mock(return_value=dict(executable=str(exe), executable_sha256=_sha256(exe)))
            self.owner._open_pidfd = Mock(return_value=70)
            self.owner._close_pidfd = Mock()
            self.owner._pidfd_pid = Mock(return_value=300)
            self.owner._alive = Mock(return_value=True)
            self.owner._send = Mock()

        def test_valid_ancestry_and_same_handle(self):
            proof = self.owner.check(300, self.launcher)
            self.assertEqual([x['pid'] for x in proof['ancestry']], [300,200,100])
            self.assertEqual(self.owner.check(300,self.launcher)['pidfd'],70)
            self.owner._open_pidfd.assert_called_once_with(300)

        def test_foreign_parent(self):
            self.states[200]['ppid'] = 0
            self.assertIsNone(self.owner.check(300,self.launcher))
            self.owner._close_pidfd.assert_called_once_with(70)
            self.owner._send.assert_not_called()

        def test_foreign_uid(self):
            self.states[300]['uids'] = (43,)*4
            self.assertIsNone(self.owner.check(300,self.launcher))

        def test_changed_executable_or_hash(self):
            self.owner._executable_proof.side_effect = ValueError('mismatch')
            self.assertIsNone(self.owner.check(300,self.launcher))

        def test_actual_executable_path_rejection(self):
            with patch.object(os, 'readlink', return_value=self.owner.exe+' (deleted)'):
                with self.assertRaises(ValueError):
                    ProfileProcessOwnership._executable_proof(self.owner,300)

        def test_actual_executable_hash_rejection(self):
            with patch.object(os, 'readlink', return_value=self.owner.exe), \
                    patch(__name__+'._sha256', return_value='0'*64):
                with self.assertRaises(ValueError):
                    ProfileProcessOwnership._executable_proof(self.owner,300)

        def test_pidfd_points_to_exited_process(self):
            self.owner._pidfd_pid.return_value = -1
            self.assertIsNone(self.owner.check(300,self.launcher))

        def test_unstable_starttime(self):
            def changed(pid):
                self.states[300]['starttime'] += 1
                return dict(executable='fixture',executable_sha256='fixture')
            self.owner._executable_proof.side_effect = changed
            self.assertIsNone(self.owner.check(300,self.launcher))

        def test_unstable_ancestry(self):
            def changed(pid):
                self.states[200]['ppid'] = 1
                return dict(executable='fixture',executable_sha256='fixture')
            self.owner._executable_proof.side_effect = changed
            self.assertIsNone(self.owner.check(300,self.launcher))

        def test_launcher_exited(self):
            self.launcher.poll.return_value = 0
            self.assertIsNone(self.owner.check(300,self.launcher))
            self.owner._open_pidfd.assert_not_called()

        def test_pidfd_exited_during_hash(self):
            self.owner._pidfd_pid.side_effect = [300,-1]
            self.assertIsNone(self.owner.check(300,self.launcher))
            self.owner._send.assert_not_called()

        def prepare_terminal(self):
            self.assertIsNotNone(self.owner.check(300,self.launcher))
            self.owner._send.reset_mock()
            self.owner._alive.return_value=False
            self.owner._terminal_snapshot=Mock(return_value=dict(pid=300,state='Z',starttime=3000,uids=[42]*4))

        def test_terminal_zombie_keeps_pinned_identity_without_signal(self):
            self.prepare_terminal()
            result=self.owner.terminal_identity(300)
            self.assertEqual(result['pidfd'],70)
            self.assertTrue(result['pidfd_terminated']);self.assertFalse(result['current_process_absent'])
            self.assertEqual(len(result['process_observations']),2)
            self.owner._send.assert_not_called()

        def test_terminal_absence_still_requires_dead_saved_pidfd(self):
            self.prepare_terminal();self.owner._terminal_snapshot.return_value=None
            self.owner._pidfd_pid.return_value=-1
            self.assertTrue(self.owner.terminal_identity(300)['current_process_absent'])
            self.owner._alive.return_value=True
            self.assertIsNone(self.owner.terminal_identity(300))

        def test_terminal_unknown_pid_is_never_adopted(self):
            self.assertIsNone(self.owner.terminal_identity(999))
            self.owner._open_pidfd.assert_not_called();self.owner._send.assert_not_called()

        def test_terminal_reused_or_live_process_rejected(self):
            self.prepare_terminal()
            for state in [dict(pid=300,state='Z',starttime=3001,uids=[42]*4),
                          dict(pid=300,state='R',starttime=3000,uids=[42]*4),
                          dict(pid=300,state='Z',starttime=3000,uids=[43]*4)]:
                with self.subTest(state=state):
                    self.owner._terminal_snapshot.return_value=state
                    self.assertIsNone(self.owner.terminal_identity(300))

        def test_terminal_live_wrong_executable_is_not_an_exit(self):
            self.prepare_terminal();self.owner._alive.return_value=True
            self.owner._executable_proof.side_effect=ValueError('different live executable')
            self.assertIsNone(self.owner.check(300,self.launcher))
            self.assertIsNone(self.owner.terminal_identity(300))

        def test_terminal_reappearing_pid_and_wrong_pidfd_rejected(self):
            self.prepare_terminal()
            self.owner._terminal_snapshot.side_effect=[None,dict(pid=300,state='Z',starttime=3000,uids=[42]*4)]
            self.assertIsNone(self.owner.terminal_identity(300))
            self.owner._terminal_snapshot.side_effect=None;self.owner._terminal_snapshot.return_value=None
            self.owner._pidfd_pid.return_value=301
            self.assertIsNone(self.owner.terminal_identity(300))

        def test_dead_handles_closed_without_signal(self):
            self.assertIsNotNone(self.owner.check(300,self.launcher))
            self.owner._send.reset_mock()
            self.owner._alive.return_value = False
            self.assertEqual(self.owner.cleanup(),dict(terminated_pids=[],issues=[]))
            self.owner._send.assert_not_called()
            self.owner._close_pidfd.assert_called_once_with(70)
            self.assertIsNone(self.owner.check(300,self.launcher))

        def test_live_cleanup_uses_only_verified_pidfd(self):
            self.assertIsNotNone(self.owner.check(300,self.launcher))
            self.owner._send.reset_mock()
            self.owner._alive.side_effect = [True,False]
            self.assertEqual(self.owner.cleanup(),dict(terminated_pids=[300],issues=[]))
            self.owner._send.assert_called_once_with(70,signal.SIGTERM)
            self.owner._close_pidfd.assert_called_once_with(70)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(OwnershipTests))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    import sys
    if sys.argv[1:] != ['--self-test']:
        raise SystemExit('Use --self-test; this module does not launch a solver.')
    raise SystemExit(_self_test())
