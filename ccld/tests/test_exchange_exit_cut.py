"""Tests for complementary receive sets and incomplete predecessor boundaries."""
import unittest
from ccld.analyzer.alltoall import ExchangeBook, replay
from ccld.analyzer.ccld_analyze import Config
from ccld.analyzer.results import compact

CFG = Config(baseline_rounds=8, baseline_skip=1, baseline_scope='signature',
             repeats=2, hang_s=3, window_s=.05, ring_wait_phases=True)


def records(*, target=1, variable=True, lost_end=(), isolated=2, observed=6,
            no_link=False, exited=True, competing=False, different=False,
            wait=True, late_data=False, second=False, delivery=0, extra_delay=False):
    n = 8
    op = 'AllToAllv' if variable else 'AllToAll'
    def e(r, seq, ms, kind='exchange', **kwargs):
        return dict(event=kind, rank=r, world_size=n, comm_hash='adef',
                    op_count=seq, mono_ns=ms*10**6, **kwargs)
    def size(i, j):
        return (1+(i+j)%4)*256 if variable else 256
    def plan(r, seq, ms, arcs, phase, kw):
        return e(r,seq,ms,phase=phase,peer_progress=arcs,mask=sum(1<<a[0] for a in arcs),**kw)
    others = [r for r in range(n) if r!=target]
    for r in range(n):
        yield e(r,0,1,'comm_init',host='n',global_rank=16+r,global_world_size=32)
    for seq in (1,2):
        for r in range(n):
            if seq==2 and (r==target or second and r==others[0]):
                continue
            kw=dict(op=op,peer_base=0,start_mono_ns=seq*10**7)
            prev = {'previous_exchange':1} if seq==2 and not (no_link and r==others[1]) else {}
            yield e(r,seq,10*seq,phase='declared',pairs=[
                [size(r,j),size(j,r)] for j in range(n)], **kw,**prev)
            if seq==1 and r not in lost_end:
                a=[]
                for j in range(n):
                    if j!=r:
                        a.extend([[2*j,2,1,size(r,j),0,1],[2*j+1,2,1,size(j,r),0,1]])
                if different and r==others[0]:
                    a[0][3]+=1
                yield plan(r,seq,12,a,'plan_seen',kw)
            if seq!=2 or others.index(r)>=observed:
                continue
            pending={target}
            if others.index(r)>=isolated:
                pending.add(others[-1] if competing else others[(others.index(r)+1)%len(others)])
            a=[]
            for j in range(n):
                if j==r:
                    continue
                if j in pending and not (late_data and j==target and r==others[1]):
                    a.append([2*j+1,1,2,delivery,12 if wait else 0,0])
                else:
                    a.append([2*j+1,2,2,size(j,r),0,1])
            yield plan(r,seq,25,a,'peer_snapshot',kw)
            if extra_delay:
                yield plan(r,seq,65,[[i,s,p,d,w*2,l] for i,s,p,d,w,l in a],'peer_snapshot',kw)
    yield e(target,0,40,'rank_stream_lost',process_exited=exited,host='n',partial_record=False)


class InterruptedExchange(unittest.TestCase):
    def decisions(self, data):
        for mode in ('replay','incremental'):
            rows=[]
            if mode=='replay':
                replay(data[::-1],rows.append,cfg=CFG)
            else:
                book=ExchangeBook(rows.append,cfg=CFG)
                for x in data:
                    book.add(x)
                book.poll()
                book.close()
            yield [r for r in rows if r.get('roots') and not r.get('provisional')]

    def test_joint_receiver_set(self):
        for target in (1,5,7):
            for isolated in (0,2):
                for rows in self.decisions(list(records(target=target,isolated=isolated))):
                    row,=rows
                    self.assertEqual((row['kind'],row['global_roots']),('H1',[16+target]))
                    self.assertEqual(row['attribution_status'],'inferred')
                    self.assertEqual(row['isolated_receivers'],isolated)
                    self.assertEqual(row['active_receivers'],6)

    def test_partial_predecessor_never_certifies_a_local_end(self):
        for target in (0,2,7):
            for rows in self.decisions(list(records(target=target,variable=False,
                                                  isolated=7,observed=7,lost_end=(target,)))):
                row,=rows
                self.assertEqual((row['op_count'],row['global_roots']), (2,[16+target]))
                self.assertEqual(row['attribution_status'],'inferred')
                self.assertFalse(row['coverage_ok'])
                self.assertFalse(compact(row)['predecessor_local_end_verified'])

    def test_unresolved_and_contradictory(self):
        for change in (dict(exited=False),dict(wait=False),dict(second=True),
                       dict(isolated=0,competing=True),dict(delivery=1),
                       dict(late_data=True),dict(late_data=True,extra_delay=True),
                       dict(lost_end=(1,2)),dict(lost_end=(2,)),dict(lost_end=(1,),no_link=True),
                       dict(lost_end=(1,),different=True),dict(lost_end=(1,),exited=False)):
            with self.subTest(change=change):
                for rows in self.decisions(list(records(**change))):
                    self.assertFalse(rows)
        data=list(records(observed=1))
        data[0:0]=[d for d in data if d.get('phase')=='peer_snapshot']*8
        for rows in self.decisions(data):
            self.assertFalse(rows)

    def test_closed_submission_gap_is_not_a_device_wait(self):
        for variable in (True,False):
            data=list(records(variable=variable,observed=0))
            peers=[dict(data[-1],rank=r,op_count=3,mono_ns=45*10**6) for r in range(8) if r!=1]
            for rows in self.decisions(data+peers):
                row,=rows
                self.assertEqual((row['global_roots'],row['kind']),([17],'H1'))
                self.assertEqual(row['evidence_scope'],'process_exit_and_exchange_admission')
                self.assertFalse(row['coverage_ok'])
                self.assertNotIn('exit_witness_ranks',row)
            bad=[peers[:-1]]
            for change in (dict(mono_ns=39*10**6),dict(host='other'),dict(process_exited=False),
                           dict(partial_record=True)):
                bad.append(peers[:-1]+[dict(peers[-1],**change)])
            for subset in bad:
                for rows in self.decisions(data+subset):
                    self.assertFalse(rows)
            drained=list(records(variable=variable,observed=0,no_link=True))
            for rows in self.decisions(drained+peers):
                row,=rows
                self.assertEqual(row['predecessor_evidence'],'group_drained_on_same_host')
            overlap=[dict(e,mono_ns=22*10**6) if e.get('phase')=='plan_seen' else e for e in drained]
            for rows in self.decisions(overlap+peers):
                self.assertFalse(rows)
            for change in (dict(exited=False),dict(lost_end=(1,)),
                           dict(second=True),dict(late_data=True,observed=6)):
                for rows in self.decisions(list(records(variable=variable,**{'observed':0,**change}))+peers):
                    self.assertFalse(rows)

    def test_unfinished_predecessor_and_live_successor(self):
        # Several missing predecessor completions. Require actual waiting
        # after local death on *different* consumers, not repeated samples.
        for variable in (False, True):
            for change in ({}, dict(second=True), dict(delivery=1), dict(exited=False),
                           dict(no_link=True), dict(different=True), dict(observed=1),
                           dict(extra_delay=False), dict(late_data=True), dict(wait=False)):
                opts = dict(variable=variable, target=1, isolated=7, lost_end=(1, 3, 4),
                            extra_delay=True)
                opts.update(change)
                events = list(records(**opts))
                for rows in self.decisions(events):
                    if change:
                        self.assertEqual(rows, [], change)
                        continue
                    result, = rows
                    self.assertEqual((result['kind'], result['global_roots']), ('H1', [17]))
                    self.assertEqual(result['attribution_status'], 'inferred')
                    self.assertFalse(result['predecessor_local_end_verified'])
                    self.assertFalse(result['coverage_ok'])
                    self.assertGreaterEqual(len(set(result['exit_witness_ranks'])), 2)
                # Moving all observers to another host invalidates timestamp order.
                for e in events:
                    if e['event'] == 'comm_init' and e['rank'] != 1:
                        e['host'] = 'remote'
                for rows in self.decisions(events):
                    self.assertFalse(rows)

    def test_cross_host_admission_uses_only_local_exit_order(self):
        data = list(records(observed=0))
        # A remote receiver can have a smaller timestamp than the local
        # process exit. Its own admission must precede its own termination.
        for e in data:
            if e['event'] == 'comm_init' and e['rank'] >= 4:
                e['host'] = 'remote'
        peers = [dict(data[-1], rank=r, op_count=3, host='n' if r < 4 else 'remote',
                      mono_ns=(45 if r < 4 else 30)*10**6) for r in range(8) if r != 1]
        for rows in self.decisions(data + peers):
            row, = rows
            self.assertEqual((row['kind'], row['global_roots']), ('H1', [17]))
            self.assertEqual(row['evidence_scope'], 'process_exit_and_exchange_admission')
            self.assertEqual(row['attribution_status'], 'inferred')
            self.assertFalse(row['coverage_ok'])
        for change in (dict(rank=0, mono_ns=39*10**6), dict(rank=5, mono_ns=19*10**6)):
            altered = [dict(x, **change) if x['rank']==change['rank'] else x for x in peers]
            for rows in self.decisions(data + altered):
                self.assertFalse(rows)
        no_link = [dict(x, previous_exchange=None) if x.get('phase') == 'declared'
                   and x['rank'] == 6 else x for x in data]
        for rows in self.decisions(no_link + peers):
            self.assertFalse(rows)
