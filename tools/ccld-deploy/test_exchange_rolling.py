"""Independent exchange frontiers must survive shared rolling storage."""
from collections import Counter, defaultdict
from pathlib import Path
import tempfile
import unittest

from ccld.tools.decode_ccld_binary import Event
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.analyzer.alltoall import ExchangeBook
import follow
import rolling


class ExchangePacing(unittest.TestCase):
    def test_only_throttle_leading_nodes_with_backlogged_peers(self):
        from types import SimpleNamespace
        pace = follow.ExchangePace()
        readers = [SimpleNamespace(pos=2) for _ in range(3)]
        def observe(rows):
            pace.observe([(None,None,None,b,None,None) for b in rows])
        observe([[('a/1/a2a', 150, b'')], [('a/2/a2a', 60, b'')], [('b/1',1,b'')]])
        self.assertEqual(pace.pause(readers, [3,3,3], set()), {0})
        self.assertEqual(pace.pause(readers, [3,2,3], set()), set())
        self.assertEqual(pace.pause(readers, [3,3,3], {1}), {1})
        # One node leads in A but trails in B, so both owners must advance.
        observe([[('b/0/a2a', 5, b'')], [('b/1/a2a', 10, b'')], []])
        self.assertEqual(pace.pause(readers, [3,3,3], set()), set())


class ExchangeStorage(unittest.TestCase):
    def test_frontiers_and_partial_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = rolling.Window(Path(tmp)/'recent.sqlite',dict(ops=0,seconds=600,mib=16))
            try:
                raw=[]
                for r in range(2):
                    def frame(kind, seq, **fields):
                        return bytes(Event(magic=0x444C4343,version=1,type=kind,seq=seq,
                                           rank=r,nranks=2,hash=42,nowNs=100+seq,**fields))
                    raw.append(frame(1,0))
                    for mode in (2,3):
                        raw.append(frame(15,11,reserved=0x31413241,mode=mode,
                                         startNs=111,frameChannels=2,frameGroups=1))
                    raw.append(frame(15,11,reserved=0x31413241,mode=2,startNs=111,
                                     frameGroups=2,bytes=(3 if r else 12)))
                    raw.append(frame(8,0))
                for e in raw:
                    w.ingest(e)
                w.flush()
                stored=list(rolling.stream(w.db,'000000000000002a',defaultdict(int)))
                self.assertEqual(Counter(stored),Counter(raw))
                meta=list(w.db.execute('SELECT kind,raw FROM meta ORDER BY kind,k'))
                parts=list(w.db.execute('SELECT k,op,body FROM parts ORDER BY part'))
                decoder=WaitDecoder()
                out=[]
                book=ExchangeBook(out.append,include_normal=True)
                follow._decode(decoder,meta,parts,{'000000000000002a':222},set(),book.add)
                decoder.finish()
                book.close()
                self.assertEqual(Counter(x['exchange_status'] for x in out),{'consistent':1,'candidate':2})
                self.assertEqual([x['plan_coverage'] for x in out if x['op']=='AllToAllv'],
                                 ['remote_plans_observed'])
            finally:
                w.db.close()

    def test_exchange_only_sealed_archive(self):
        import contextlib
        import io
        import json
        for missing in (False, True):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                folder = base / 'rolling/node-0'
                folder.mkdir(parents=True)
                window = rolling.Window(folder/'recent.sqlite', dict(ops=0, seconds=600, mib=16))
                for rank in range(2):
                    def send(kind, seq=0, **attrs):
                        window.ingest(bytes(Event(magic=0x444C4343, version=1, type=kind,
                                                  seq=seq, rank=rank, nranks=2, hash=42,
                                                  nowNs=102, **attrs)))
                    send(1)
                    for seq,mode in ((1,1),(2,2)):
                        if missing and rank and seq == 2:
                            continue
                        attrs=dict(reserved=0x31413241, mode=mode, startNs=102)
                        send(15,seq,frameChannels=2,frameGroups=1,**attrs)
                        if mode == 2:
                            send(15,seq,frameGroups=2,bytes=3 if rank else 12,**attrs)
                    send(8)
                rolling.post(folder/'status.json',window.finish())
                with contextlib.redirect_stdout(io.StringIO()) as buf:
                    self.assertEqual(rolling.review(base,1,[]),not missing)
                item=json.loads((base/'retention.json').read_text())['communicators']['000000000000002a']
                self.assertEqual((item['operations'],item['exchange_operations']), (0,2))
                self.assertEqual(item['exchange_coverage_ok'],not missing)
                if missing:
                    record = json.loads(buf.getvalue())
                    self.assertEqual(record['exchange_status'],'incomplete')
                    self.assertNotEqual(record['kind'],'H2')
                    self.assertFalse(record['roots'])
                else:
                    self.assertFalse(buf.getvalue())

    def test_live_launcher_distinguishes_plans_from_fragments(self):
        import json
        from ccld_run import summary_ok
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            log = path/'analysis.jsonl'
            summary = dict(category='summary', nodes=1, events={'comm_init':2,'exchange':4},
                           incomplete_communicators=0, communicators_with_gaps=0)
            log.write_text(json.dumps(summary))
            self.assertFalse(summary_ok(path,1))
            summary['completed_operations']={'AllToAllv':2}
            log.write_text(json.dumps(summary))
            self.assertTrue(summary_ok(path,1))
            gap = dict(category='exchange',exchange_status='incomplete',plan_coverage='incomplete')
            log.write_text(json.dumps(gap)+'\n'+json.dumps(summary))
            self.assertFalse(summary_ok(path,1))

    def test_only_matching_checked_completion_retires_pending(self):
        import json
        from ccld_run import summary_ok
        provisional = dict(category="exchange", comm_hash="abc", op_count=3, op="AllToAllv",
                           provisional=True, kind="H1", exchange_status="pending",
                           plan_coverage="pending", evidence_scope="peer_progress")
        end = dict(provisional, provisional=False, kind="undetermined", exchange_status="consistent",
                   plan_coverage="remote_plans_observed", peer_coverage="complete",
                   observed_directions=12, expected_directions=12, mismatch_count=0, unknown_edges=0)
        summary = dict(category="summary",nodes=1,events={"comm_init":4,"exchange":45},
                       incomplete_communicators=0,communicators_with_gaps=0,completed_operations={"AllToAllv":4})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for follow,ok in (([],False),([end],True),([dict(end,op_count=4)],False),
                              ([dict(end,comm_hash="other")],False),([dict(end,unknown_edges=1)],False),
                              ([dict(end,observed_directions=11)],False),
                              ([dict(end,mismatch_count=1)],False),([dict(end,op="AllToAll")],False),
                              ([dict(end,exchange_status="incomplete"),end],False)):
                rows=[provisional,*follow,summary]
                (path/"analysis.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
                self.assertEqual(summary_ok(path,1),ok)
