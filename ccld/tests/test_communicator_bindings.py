"""Only attested publisher identity can register a lazy PP communicator."""
import unittest
from ccld.analyzer.communicator_bindings import CommunicatorBindings

class Bindings(unittest.TestCase):
 def setUp(self):
  self.x=CommunicatorBindings({61:('tp',(0,1)),65:('tp',(8,9)),63:('pp',(0,8))})
 def reg(self,c,i,pid,node,n=2):
  return ('native',dict(event='registration',comm_hash=c,rank=i,pid=pid,world_size=n,_origin=node))
 def prime(self,c,i,n,origin):
  return ('native',dict(event='entered',op='AllReduce',datatype='ncclFloat32',count=n,rank=i,world_size=2,comm_hash=c,_origin=origin))
 def seed(self):
  return [self.reg('a',0,44,0),self.reg('b',0,55,1),self.prime('a',0,61,0),self.prime('b',0,65,1)]
 def test_late_real_registration(self):
  self.x.feed([self.reg('new',0,44,0),self.reg('new',1,55,1)])
  result=self.x.feed(self.seed())
  self.assertEqual(result['new'],('pp',(0,8),0))
  self.assertFalse(self.x.feed([]))
 def test_absent_registration_is_not_inferred(self):
  self.x.feed(self.seed())
  self.assertFalse(self.x.feed([self.reg('new',0,44,0)]))
 def test_opposing_rank_order(self):
  self.x.feed(self.seed())
  self.assertEqual(self.x.feed([self.reg('new',1,44,0),self.reg('new',0,55,1)])['new'][1],(8,0))
 def test_mismatched_pid(self):
  self.x.feed(self.seed())
  self.assertFalse(self.x.feed([self.reg('new',0,444,0),self.reg('new',1,55,1)]))
 def test_other_axis_is_not_pp(self):
  self.x.feed(self.seed()+[self.reg('a',1,66,0),self.prime('a',1,61,0)])
  self.assertFalse(self.x.feed([self.reg('new',0,44,0),self.reg('new',1,66,0)]))
 def test_conflicting_local_publisher(self):
  self.x.feed(self.seed())
  self.x.feed([self.reg('new',0,44,0)])
  self.assertFalse(self.x.feed([self.reg('new',0,77,0),self.reg('new',1,55,1)]))
  self.assertIn('new',self.x.invalid)
 def test_node_identity_cannot_be_guessed(self):
  self.x.feed([self.reg('a',0,44,1),self.reg('b',0,55,1),self.prime('a',0,61,1),self.prime('b',0,65,1)])
  self.assertFalse(self.x.feed([self.reg('new',0,44,1),self.reg('new',1,55,1)]))
