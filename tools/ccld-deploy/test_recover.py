import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from test_follow import event, Event
import recover
import rolling
from ccld.tools.live_transport import rank_stream_lost_record


def raw(kind, rank, op, stamp, host=b'A'):
    e = Event.from_buffer_copy(event(kind, rank, op, stamp, 100 if kind == 3 else 0))
    e.host = host
    return bytes(e)


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / 'rolling/node-0'
        self.folder.mkdir(parents=True)
        self.file = self.folder / 'recent.sqlite'
        rolling.post(self.root / 'job.json', dict(nodes=1, mode='offline'))
        self.w = rolling.Window(self.file, dict(ops=0, seconds=1200, mib=1024))
        self.addCleanup(self.w.db.close)
        for r in (0, 1):
            self.w.ingest(raw(1, r, 0, 1))
            self.w.ingest(raw(2, r, 1, 1000))
        self.w.flush()

    def evidence(self, **kw):
        exited = kw.get('exited', True)
        loss = rank_stream_lost_record((42, 1, 2), 1, exited, b'A', partial=kw.get('partial', False))
        when = Event.from_buffer_copy(loss).nowNs
        self.w.ingest(loss)
        self.w.ingest(raw(3, 0, 1, when + kw.get('delta', 1000), kw.get('host', b'A')))
        self.w.flush()

    def test_unsealed(self):
        self.evidence()
        (self.root / 'collector-failed-0').touch()
        before = self.file.read_bytes()
        rows = list(recover.recover(self.root))
        self.assertEqual(rows[0]['category'], 'coverage_gap')
        self.assertEqual(rows[1]['seal'], 0)
        self.assertEqual(rows[-1]['global_rank'], 5)
        self.assertEqual(rows[-1]['same_host_waits'], {1: [0]})
        self.assertFalse(any(r.get('roots') for r in rows))
        self.assertEqual(self.file.read_bytes(), before)
        self.assertFalse((self.folder/'status.json').exists())

    def test_no_fabricated_exit_from_peer_absence(self):
        self.assertFalse(any(r['category']=='recovered_evidence' for r in recover.recover(self.root)))

    def test_partial_loss(self):
        self.evidence(partial=True)
        self.assertFalse(list(recover.recover(self.root))[-1]['same_host_waits'])

    def test_unverified_disconnect(self):
        self.evidence(exited=False)
        result = list(recover.recover(self.root))[-1]
        self.assertEqual(result['kind'], 'stream_loss')
        self.assertFalse(result['same_host_waits'])

    def test_earlier_peer(self):
        self.evidence(delta=-1000)
        self.assertFalse(list(recover.recover(self.root))[-1]['same_host_waits'])

    def test_socket_failure_keeps_complete_frames(self):
        def receive(emit):
            emit(raw(3, 0, 1, 3000))
            raise ValueError('connection interrupted')
        with self.assertRaisesRegex(ValueError, 'connection interrupted'):
            rolling.drain(self.w, receive)
        rows = list(recover.recover(self.root))
        self.assertEqual(rows[1]['payload_records'], 3)
        self.assertEqual(rows[1]['seal'], 0)

    def test_bad_payload_and_partial_journal(self):
        self.evidence()
        with self.w.db:
            self.w.db.execute("UPDATE parts SET body=x'00'")
        watch = self.root / 'watch.jsonl'
        watch.write_text(json.dumps(dict(category='rank_liveness', kind='rank_exit', roots=[1])) + '\n{"kind"')
        rows = list(recover.recover(self.root))
        self.assertEqual([x['category'] for x in rows], ['coverage_gap', 'historical_watch',
                                                       'coverage_gap', 'coverage_gap'])

    def test_invalid_commit_boundary(self):
        self.evidence()
        with self.w.db:
            self.w.db.execute('UPDATE pulse SET head=0')
        self.assertEqual(list(recover.recover(self.root))[-1]['category'], 'coverage_gap')


if __name__ == '__main__':
    unittest.main()
