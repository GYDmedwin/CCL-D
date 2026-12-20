"""A repeated direction is useful only inside a proven no-progress interval."""
import unittest
from ccld.analyzer.hang_evidence import ProgressHistory
from ccld.analyzer.tree_hang import tree_hang, tie_direction
from ccld.tests.test_tree_wait import states


def verify(issue=None):
    refs = states()
    for rank, e in refs.items():
        e.update(event='complete', op_count=1, mono_ns=80, start_mono_ns=40, duration_ns=40,
                 world_size=4, rank=rank, comm_hash='tree', algorithm='Tree', protocol='Simple',
                 count=16, datatype='float32', reduction_op='sum', op='AllReduce')
        e['channels'][0].update(send_count=2, recv_count=2)
    samples = {r: [] for r in refs}
    for j in range(6):
        for rank, e in states().items():
            c = e['channels'][0]
            work = rank in ((0, 3) if issue == 'outside' else (0, 2))
            c.update(send_count=int(work), recv_count=int(work))
            for peer in c['tree_wait_peers']:
                v = peer['data_spins']
                peer['data_spins'] = v if issue == 'stale' else v*(j+1)
                if issue == 'change' and j>=3 and rank==0 and peer['rank']==1:
                    peer['data_spins'] += 1000*(j-3)
            item = dict(refs[rank], channels=[c], event='snapshot', op_count=2,
                        start_mono_ns=100, mono_ns=110+20*j, duration_ns=10+20*j)
            samples[rank].append(item)
    hist = {r: ProgressHistory() for r in refs}
    for r, series in samples.items():
        for x in series:
            hist[r].add(x, 80)
    current={r:v[-1] for r,v in samples.items()}
    row=tree_hang(current,[refs],80)
    hosts={r:'h' for r in refs}
    if issue=='clock':
        hosts[0]='other'
    if issue=='short':
        samples[2]=samples[2][-2:]
    if issue=='lost':
        samples[1][1]['_phase_capacity_lost']=True
    if issue=='reversed':
        samples[1][2]['channels'][0]['tree_wait_peers'][0]['data_spins']=0
    if issue=='saturated':
        samples[1][5]['channels'][0]['tree_wait_peers'][0]['data_spins']=2**32-1
    if issue=='no_plateau':
        hist[0].invalid=True
    if issue=='churn':
        samples[2][3]['comm_hash']='b'
    if issue=='missing':
        del samples[1]
    tie_direction(row,current,hosts,hist,refs,samples,80,.2)
    return row


class TreeTie(unittest.TestCase):
    def test_direction_inside_plateau(self):
        d=verify()
        self.assertEqual((d['kind'],d['roots'],d['progress_tie']), ('H3',[3],[1,3]))

    def test_veto_ambiguous_or_partial_progress(self):
        for issue in ('clock','short','lost','reversed','saturated','no_plateau',
                      'churn','missing','outside','stale','change'):
            with self.subTest(issue=issue):
                d=verify(issue)
                self.assertEqual((d['kind'],d['roots']),('undetermined',[]))


def group(op, sender=3, *, queued=0):
    rows = states()
    for r,e in rows.items():
        c = e['channels'][0]
        e.update(event='complete', world_size=4, rank=r, comm_hash='test',
                 op_count=op, n_channels=1, start_mono_ns=10000000,
                 mono_ns=20000000, duration_ns=10000000)
        c.update(send_count=1, recv_count=1)
        if queued and r == 0:
            e.update(start_mono_ns=10000000+queued,duration_ns=10000000-queued)
        for edge in c['tree_wait_peers']:
            edge['data_spins'] = 1000 if edge['rank']==sender else 2
    return rows


class TreeService(unittest.TestCase):
    def test_separate_release_and_inherited_arrivals(self):
        from ccld.analyzer.tree_wait import service_episode
        from ccld.analyzer.ccld_analyze import Config
        prev = {r:(0,10000000) for r in range(4)}
        a=service_episode(None,9,group(9),prev,1,Config())
        self.assertEqual(a[:3],(9,3,1))
        shifted=dict(prev)
        shifted[0]=(0,12000000)
        q=group(10,queued=2000000)
        b=service_episode(a,10,q,shifted,1,Config())
        self.assertEqual(b[:3],(10,3,2))
        self.assertIsNone(service_episode(a,10,q,prev,1,Config()))
        self.assertIsNone(service_episode(a,10,q,{r:(0,19700000)for r in prev},1,Config()))
        self.assertIsNone(service_episode(None,10,q,shifted,1,Config()))
        self.assertEqual(service_episode(a,11,group(11),prev,1,Config())[:3],(11,3,1))

    def test_only_unaffected_reduction_can_corroborate(self):
        from ccld.analyzer.tree_wait import branch_owner
        from ccld.analyzer.ccld_analyze import Config
        refs=[group(o,None) for o in range(3)]
        for ref in refs:
            for e in ref.values():
                e.update(first_progress_observed_mono_ns=10100000, mono_ns=10200000, duration_ns=200000)
        prev={r:(0,10000000)for r in range(4)}
        def cut(owner, late=(2,), prior=refs, mark=11000000):
            x=group(5,owner)
            for r in late:
                x[r].update(start_mono_ns=19000000,duration_ns=1000000)
            if mark is not None:
                x[owner].update(first_progress_observed_mono_ns=mark)
            return branch_owner(x,late,prev,1,prior,Config())
        self.assertEqual(cut(3),3)
        # The very same high wait is also possible when a normally
        # progressing peer starts later. Missing stamps cannot confirm it.
        for mark in (None, 10100000, 19000000, 21000000):
            self.assertIsNone(cut(3,mark=mark))
        self.assertIsNone(cut(2))
        self.assertIsNone(cut(3,(1,)))
        self.assertIsNone(cut(3,prior=refs[:2]))
        self.assertIsNone(cut(3,prior=refs[:2]+[group(4)]))
        refs[0][1]['channels'][0]['tree_wait_peers'].clear()
        self.assertIsNone(cut(3))

    def test_first_completion_uses_matching_history(self):
        from ccld.analyzer.tree_wait import service_episode
        from ccld.analyzer.ccld_analyze import Config
        prev = {r:(0,10000000) for r in range(4)}
        def vote(fast):
            return service_episode(None,9,group(9),prev,4,Config(),fast=fast)
        self.assertIsNone(vote(4))
        self.assertIsNone(vote(0))
        self.assertEqual(vote(1)[:3],(9,3,1))


class CompletedTree(unittest.TestCase):
    def fixture(self, issue=None):
        from ccld.analyzer.ccld_analyze import Config
        from ccld.analyzer.live import Communicator
        from ccld.analyzer.tree_hang import common_prefix
        h = {r:ProgressHistory() for r in range(4)}
        track = Communicator('test', 4, Config(single_operation_proof=True, ring_wait_phases=True), lambda x: None)
        hosts = dict.fromkeys(h, 'one')
        for j in range(1, 221):
            for r, e in group(1).items():
                if r == 0 and j > 100:
                    continue
                ticks = int(r in (0,2)) + int(r == 1 and j > 100)
                if issue == 'different' and r == 1:
                    ticks = int(j > 40)
                if issue == 'reverse' and r == 2 and j == 37:
                    ticks = 0
                c=e['channels'][0]
                c.update(send_count=ticks, recv_count=ticks)
                e.update(event='snapshot',algorithm='Tree',mono_ns=10000000+j, duration_ns=j)
                h[r].add(e,40)
                track._record_phase(1,r,e)
        phases=track.phase_samples[1]
        self.assertEqual(track.phase_size,4*track.MAX_PHASE_SNAPSHOTS)
        final=group(1)
        for r,e in final.items():
            j=101 if r==0 else 221
            e.update(algorithm='Tree',mono_ns=10000000+j,duration_ns=j)
        if issue=='conflict':
            final[2]['_terminal_conflict']=True
        if issue=='gap':
            del phases[2]
        if issue=='cross':
            hosts[3]='other'
        if issue=='stale':
            phases[0]=[e for e in phases[0] if e['duration_ns']<48]
        if issue=='changed':
            final[2]['comm_hash']='new'
        return common_prefix(final,hosts,h,None,phases,40)

    def test_disjoint_late_plateau_does_not_hide_prefix(self):
        p=self.fixture()
        self.assertEqual(len(p),4)
        self.assertTrue(all(q.plateau[1] <= 10000100 for q in p.values()))

    def test_invalid_prefix_cannot_promote(self):
        for issue in ('different','reverse','conflict','gap','cross','stale','changed'):
            with self.subTest(issue=issue):
                self.assertIsNone(self.fixture(issue))


class InheritedProgress(unittest.TestCase):
    def test_parent_needs_progress_beyond_child_wait(self):
        from ccld.analyzer.tree_wait import branch_owner
        from ccld.analyzer.ccld_analyze import Config
        refs = [group(k, None) for k in (1,2,3)]
        for ref in refs:
            for e in ref.values():
                e.update(first_progress_observed_mono_ns=10100000,
                         mono_ns=10200000, duration_ns=200000)
        prev = dict.fromkeys(range(4), (0,10000000))
        review = set()
        def vote(child, released=10000000):
            review.clear()
            x = group(5,1)
            x[2].update(start_mono_ns=19000000, duration_ns=1000000)
            x[1]['first_progress_observed_mono_ns'] = 11900000
            if child is not None:
                x[3]['first_progress_observed_mono_ns'] = child
            prev[1] = (0,released)
            return branch_owner(x,(2,),prev,1,refs,Config(),unresolved=review)
        self.assertEqual(vote(10150000),1)
        self.assertIsNone(vote(11850000))
        self.assertFalse(review)
        # A high directional residual with inconclusive progress
        # is neither a second cause nor proof of an isolated late input.
        self.assertIsNone(vote(11500000))
        self.assertEqual(review,{1})
        self.assertIsNone(vote(None))
        self.assertIsNone(vote(10150000,11850000))
