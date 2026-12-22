"""First-hop evidence may complement late entry, never replace it."""
from types import SimpleNamespace as NS
import unittest

from ccld.analyzer.admission import AdmissionEvidence
from ccld.analyzer.ccld_analyze import finalize_ring_roots, _locate_progress
from ccld.analyzer.ring_wait import FirstSendHistory, confirm_first_send
from ccld.tests.test_hang_history import fixture


def sample(ticks=90):
    result = {}
    for r in range(4):
        channels = [dict(id=i, ring_prev=(r-1)%4, ring_next=(r+1)%4, send_count=3,
                         recv_count=3, wait_data_spins=12) for i in range(2)]
        v = ticks if r==0 else 80
        result[r] = dict(protocol='Simple', channels=channels, _first_send=(3,v,v+9),
                         start_mono_ns=10**9+(r==2)*10**7)
    return result


class FirstSendTests(unittest.TestCase):
    def setUp(self):
        self.cfg = NS(baseline_rounds=4, slow_threshold=3, repeats=2)
        self.book = FirstSendHistory(self.cfg)
        for i in range(4):
            self.book.observe(i,sample(),None,self.cfg,True,1)
        self.delay = AdmissionEvidence(12e6,2,2,12e6)

    def emit(self, op, states):
        return self.book.observe(op,states,self.delay,self.cfg,False,1)

    def test_only_confirmed_roles_can_veto(self):
        self.assertIsNone(self.emit(5,sample(1800)))
        proof = self.emit(6,sample(1800))
        self.assertEqual(proof['sender'],0)
        item = dict(kind='S1', roots=[2],compute_roots=[2],communication_roots=[0,1,2,3])
        finalize_ring_roots(item)
        result = confirm_first_send(item,proof)
        self.assertEqual((result['kind'],result['roots']),('S3',[0,2]))
        self.assertNotIn('communication_candidates',result)
        for bad in [dict(service_status='bounded_by_input_wait'),dict(communication_roots=[1]),
                    dict(compute_roots=[1]),dict(kind='detected')]:
            self.assertEqual(confirm_first_send(dict(item,**bad),proof),dict(item,**bad))

    def test_unresolved_direction_requires_confirmed_admission(self):
        self.emit(5,sample(1800))
        proof = self.emit(6,sample(1800))
        item = dict(kind='undetermined',roots=[],compute_candidates=[2],
                    service_status='direction_unresolved')
        self.assertEqual(confirm_first_send(item,proof)['kind'],'S3')
        self.assertIs(confirm_first_send(item,dict(proof,admission_confirmed=False)),item)
        self.assertEqual(confirm_first_send(dict(item,service_status='bounded_by_input_wait'),proof)['kind'],
                      item['kind'])

    def test_missing_conflict_or_uniform_slowdown_interrupts_run(self):
        for i,why in enumerate(['gap','same','no_wait','absent','bad_mask','misroute','same_owner']):
            seq = 6+4*i  # disjoint runs
            self.assertIsNone(self.emit(seq-1,sample(1800)))
            row = sample(1800)
            if why=='gap':
                row[3]['_coverage_lost']=True
            elif why=='same':
                for e in row.values():
                    e['_first_send']=(3,1800,2000)
            elif why=='no_wait':
                for ch in row[1]['channels']:
                    ch['wait_data_spins']=0
            elif why=='absent':
                row[0].pop('_first_send')
            elif why=='bad_mask':
                row[0]['_first_send']=(4,1800,1801)
            elif why=='misroute':
                row[1]['channels'][0]['ring_prev']=3
            else:
                row[2]['_first_send'],row[0]['_first_send']=row[0]['_first_send'],(3,90,92)
            self.assertIsNone(self.emit(seq,row))
            self.assertIsNone(self.emit(seq+1,sample(1800)))

    def test_queued_tie_preserves_candidates(self):
        _,trace,_=fixture(lag=(1,3))
        states={r['rank']:dict(r,wait_probe=True) for r in trace}
        hang={}
        _locate_progress(hang,states,4,(),10**9)
        self.assertEqual((hang['kind'],hang['roots'],hang['candidate_ranks']),
                         ('undetermined',[],[1,3]))
