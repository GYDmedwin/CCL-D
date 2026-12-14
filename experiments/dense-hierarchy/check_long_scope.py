"""Exercise long/fast publication, race with close, ambiguous and invalid forward association."""
from ccld.analyzer.cp_admission import LongScope,ScopeSampler
from ccld.analyzer.pipeline_tail import PipelineTail
from unittest.mock import patch
import threading,os,tempfile,time,json
from pathlib import Path
def forward_backward_pipelining_without_interleaving(): pass
f=forward_backward_pipelining_without_interleaving
tail=PipelineTail(1)
assert tail.next_send() is None
tail.begin(f,[1,33,65,97])
assert tail.next_send()==(33,1,0)
tail.submitted([dict(direction='recv',peer=33),dict(direction='send',peer=33),dict(direction='send',peer=66)])
assert tail.next_send()==(33,2,0)
tail.end()
assert tail.next_send() is None
tail.begin(f,[1,33,65,97])
assert tail.next_send()==(33,2,0)
foreign=[]
t=threading.Thread(target=lambda:foreign.append(tail.next_send()))
t.start();t.join()
assert foreign==[None]
tail.end()
tail.begin(lambda:None,[1,33,65,97])
assert tail.next_send() is None
last=PipelineTail(97)
last.begin(f,[1,33,65,97])
assert last.next_send() is None
with tempfile.TemporaryDirectory()as q:
 os.environ['NCCL_CCLD_NODE_SOCKET']=str(Path(q)/'node')
 s=LongScope(1)
 r=ScopeSampler(q,0)
 def invoke(fn):return s.invoke(fn,13,15,2048,(1,9),(33,2,0))
 assert invoke(lambda:42)==42 and not s.path.exists()
 try:invoke(lambda:1/0)
 except ZeroDivisionError:pass
 assert s.active==None and not s.path.exists()
 ev=threading.Event()
 def bk():
  time.sleep(.05);s.poll();ev.set()
 t=threading.Thread(target=bk);t.start()
 def wait():
  assert ev.wait(1)
  rows=list(r.poll(time.monotonic_ns()));assert len(rows)==1
  a=rows[0]['call'];assert a['pp_tail']==[33,2,0] and a['ordinal']==15
 invoke(wait)
 t.join()
 assert not s.path.exists() and s.counters==[3,1,0]
 assert list(r.poll(time.monotonic_ns()+50000000))[0]['call']=={}
 try:invoke(lambda:invoke(lambda:None))
 except RuntimeError:pass
 else:raise AssertionError
 assert s.active==None
 # A delayed worker racing a finished call cannot reopen its file.
 read=threading.Event();finish=threading.Event();release=threading.Event()
 def gated(*args,**kw):
  read.set();assert finish.wait(2);return '{}'
 def poll():
  release.wait(1);time.sleep(.04);s.poll()
 with patch('ccld.analyzer.cp_admission.json.dumps',gated):
  t=threading.Thread(target=poll);t.start()
  invoke(lambda:(release.set(),read.wait(2)))
  finish.set();t.join()
 assert read.is_set()and not s.path.exists() and s.active==None and not s.broken
 print('OK lifecycle: no publication for fast, failed or returned calls, one for persistent scope')
 print('OK PP tail: same-thread only, ordinal continuity across schedule calls, unsupported order or terminal stage unknown')
