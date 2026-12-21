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
