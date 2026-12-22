import json
import os
import unittest
from unittest.mock import patch
from ccld.tools import seats, ep_launch as cli


class Placement(unittest.TestCase):
    def setUp(self):
        self.plan = [[[4,5],6],[[0,1],2]]
        self.cpus = set(range(8))

    def test_shared_numa(self):
        self.assertEqual(seats.groups({0:[5,1,4,3,0,2]},[0,0],3),
                         [[[0,1],2],[[3,4],5]])

    def test_pci_order(self):
        self.assertEqual(seats.groups({0:[0,1,2,3],1:[4,5,6,7]},[1,0],3),self.plan)

    def test_layout_errors(self):
        for a,b,c in [({0:[0,1]},[0],3),({0:[0,1,2]},[1],3),
                      ({0:[0,0,2]},[0],3),({0:[0,1,2]},[0,0],3)]:
            with self.assertRaises(ValueError):
                seats.groups(a,b,c)

    def test_reject_overlap(self):
        with self.assertRaises(ValueError):
            cli.validate([[[0,1],6],[[6,3],5]],2,self.cpus)
        with self.assertRaises(ValueError):
            cli.validate(self.plan,2,{0,1,2})

    def _run(self,online,conflict=False):
        selected = {0,1,2,4,5,6}
        with patch.dict(os.environ,dict(LOCAL_RANK='1',LOCAL_WORLD_SIZE='2'),clear=True), \
             patch.object(seats,'layout',return_value=self.plan), \
             patch.object(os,'sched_getaffinity',create=True,side_effect=[self.cpus,selected,selected,{0,1}]), \
             patch.object(os,'sched_setaffinity',create=True) as bind:
            cli.node(2,online)
            bind.assert_called_once_with(0,selected)
            bind.reset_mock()
            if conflict:
                os.environ['CCLD_PERCENT_WORKER_CPU']='4'
                with self.assertRaises(ValueError):
                    cli.rank()
                bind.assert_not_called()
                return
            self.assertEqual(json.loads(os.environ['CCLD_EP_CPU_PLAN']),self.plan)
            cli.rank()
            bind.assert_called_once_with(0,{0,1})
            self.assertEqual(os.getenv('CCLD_PERCENT_WORKER_CPU'),'2' if online else None)

    def test_online(self):
        self._run(True)

    def test_stock(self):
        self._run(False)

    def test_conflict(self):
        self._run(True,True)

    def test_sidecar(self):
        with patch.dict(os.environ,{'CCLD_EP_CPU_PLAN':json.dumps(self.plan)},clear=True), \
             patch.object(os,'sched_getaffinity',create=True,side_effect=[self.cpus,{6,2}]), \
             patch.object(os,'sched_setaffinity',create=True) as bind:
            seats.sidecar('agent',2)
            bind.assert_called_once_with(0,{6,2})
            with self.assertRaises(ValueError):
                seats.sidecar('center',3)
