"""Exercise the shipped ELF and rank socket with a deterministic host runtime, no GPU required."""
from pathlib import Path
import argparse
import ctypes as C
import json
import os
import socket
import subprocess
import sys
import tempfile

def child(backend, fake, profile, admission=False):
    D=C.CDLL(None)
    mock=C.CDLL(str(fake), mode=C.RTLD_GLOBAL)
    p="cuda" if backend=="cuda" else "hip"
    def f(name,args):
        fn=getattr(D,name); fn.argtypes=args; fn.restype=C.c_int; return fn
    P=C.c_void_p
    event=P(); consumer=P()
    assert f(p+"EventCreateWithFlags",[C.POINTER(P),C.c_uint])(C.byref(event),2)==0
    assert f(p+"StreamCreateWithPriority",[C.POINTER(P),C.c_uint,C.c_int])(C.byref(consumer),0,0)==0
    record=f(p+"EventRecord",[P,P]); wait=f(p+"StreamWaitEvent",[P,P,C.c_uint])
    enter=D.ccldPassiveEnter
    enter.argtypes=[C.c_uint64,C.c_uint64,C.c_int,C.c_int,C.c_size_t,C.c_int]
    path=Path(os.environ["CCLD_HANDOFF_DIR"])/"0000000000000123-0.sock"
    def request(msg):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(2)
            sock.connect(str(path)); sock.sendall((msg+"\n").encode())
            return sock.recv(256).decode().split()
    if admission:
        pp=D.ccldPassivePpEndpoint
        pp.argtypes=enter.argtypes
        pp.restype=enter.restype=None
        def prefix(n, is_pp=False, member=0):
            verb="PP_PREFIX" if is_pp else "ADMISSION"
            assert request(f"{verb} 123 {member}")==["ADMISSION",str(n)]
        begin=D.ccldPassiveBeginDpReceipt
        begin.restype=None
        end=D.ccldPassiveEndDpReceipt
        end.argtypes=[C.POINTER(C.c_uint64)]
        data=(C.c_uint64*8)()
        begin()
        enter(0x123,1,0,0,consumer.value,1)
        assert end(data)==1 and list(data)[:3]==[0x123,1,0]
        def status(pid,instance,token):
            return request(f"DP_STATE 123 1 0 {pid} {instance} {token}")[1]
        pid,instance,token=data[5:]
        reader_path=os.getenv("CCLD_DP_READER")
        if reader_path:
            # Use a real external reader. POSIX process locks are visible
            # only to other processes.
            import subprocess as sp
            reader_code = """
import sys,ctypes as C
lib=C.CDLL(sys.argv[1])
lib.ccldOpenDpPage.argtypes=[C.c_char_p,C.c_uint64,C.c_uint64]
lib.ccldOpenDpPage.restype=C.c_void_p
lib.ccldReadDpPage.argtypes=[C.c_void_p,C.POINTER(C.c_uint64)]
lib.ccldCloseDpPage.argtypes=[C.c_void_p]
lib.ccldCloseDpPage.restype=None
q=(C.c_uint64*8)(*map(int,sys.argv[3:]))
pid,boot=q[5:7]
page=sys.argv[2].encode()
assert not lib.ccldOpenDpPage(page,pid,boot+1)
h=lib.ccldOpenDpPage(page,pid,boot)
assert h
print(lib.ccldReadDpPage(h,q))
for k in range(8):
    q[k]+=1
    assert lib.ccldReadDpPage(h,q)==0
    q[k]-=1
lib.ccldCloseDpPage(h)
"""
            def probe(q):
                import sys
                page=str(path.parent/f"dp-{pid}-{instance}.page")
                env={k:v for k,v in os.environ.items() if k!="LD_PRELOAD"}
                return int(sp.check_output([sys.executable,"-c",reader_code,reader_path,
                                           page,*map(str,q)],env=env,timeout=10))
            assert probe(data)==1
        assert status(pid,instance,token)=="1"
        assert status(pid+1,instance,token)=="0"
        assert status(pid,instance+1,token)=="0"
        assert status(pid,instance,token+1)=="0"
        finish=D.ccldPassiveComplete
        finish.argtypes=[C.c_uint64,C.c_uint64]
        finish.restype=None
        finish(0x123,1)
        assert status(pid,instance,token)=="2"
        if reader_path:
            assert probe(data)==2
            saved=(C.c_uint64*8)(*data)
            begin()
            enter(0x125,1,0,0,consumer.value,1)
            assert end(data)==1 and probe(data)==1
            assert probe(saved)==0
            discard=D.ccldPassiveDiscard
            discard.argtypes=finish.argtypes
            discard.restype=None
            discard(0x125,1)
            assert probe(data)==0
            batch=D.ccldPassiveEndDpBatch
            batch.argtypes=[C.POINTER(C.c_uint64),C.c_uint]
            buf=(C.c_uint64*128)()
            begin()
            for op in (5,6,7):
                enter(0x126,op,0,0,consumer.value,1)
            assert batch(buf,3)==1
            rows=[buf[i:i+8] for i in range(0,24,8)]
            assert [r[1] for r in rows]==[5,6,7] and len({r[7] for r in rows})==3
            finish(0x126,6)
            assert list(map(probe,rows))==[1,2,1]
            discard(0x126,5)
            assert list(map(probe,rows))==[0,2,1]
            def submit_peer(pc,pn,member):
                # A bare PP callback only advances the admission prefix.
                # Demand a real submission key before testing collisions.
                D.ccldPassiveBeginSubmission.restype=None
                D.ccldPassiveBeginSubmission()
                pp(pc,pn,member,0,consumer.value,1)
                result=(C.c_uint64*3)()
                assert D.ccldPassiveEndSubmission(result)==1
                assert tuple(result[:2])==(pc,pn)
            # Observed on rank 38. Both native keys hash to tracker slot 5455.
            c=0xa2264a7566b22896
            peer=(0xb23c88ad88cb75a0,(1<<63)+144)
            begin()
            for k in (24,25):
                enter(c,k,1,0,consumer.value,1)
            assert batch(buf,2)==1
            pair=[buf[:8],buf[8:16]]
            submit_peer(*peer,0)
            finish(*peer)
            assert list(map(probe,pair))==[1,1]
            finish(c,25)
            discard(c,24)
            assert list(map(probe,pair))==[0,2]
            # Four live DP entries in the same tracker slot. The oldest
            # loses coverage. Its late completion cannot revive the receipt.
            keys=list(zip([1345, 4316, 4779, 7970],range(26,30)))
            saved=[]
            for k in keys:
                begin()
                enter(*k,0,0,consumer.value,1)
                assert end(data)==1
                saved.append(list(data))
            finish(*keys[0])
            assert list(map(probe,saved))==[0,1,1,1]
            discard(*keys[1])
            begin()
            enter(*keys[2],0,0,consumer.value,1)
            assert end(data)==0
            finish(*keys[2])
            finish(*keys[3])
            assert list(map(probe,saved))==[0,0,0,2]
            for op,rank,valid,n in [(9,0,1,2),(8,1,1,2),(8,0,0,2),(8,0,1,3)]:
                begin()
                enter(0x127,7,0,0,consumer.value,1)
                enter(0x127,op,rank,0,consumer.value,valid)
                assert batch(buf,n)==0
        begin()
        enter(0x124,1,0,0,consumer.value,1)
        enter(0x124,2,0,0,consumer.value,1)
        assert end(data)==0
        assert end(data)==0
        prefix(1)
        prefix(0,True)
        prefix(0,member=1)
        for i in (1,2):
            pp(0x123,(1<<63)+i,0,0,consumer.value,i%2)
            prefix(i,True)
            prefix(1)
        enter(0x123,3,0,0,consumer.value,1)
        enter(0x123,2,0,0,consumer.value,1)
        prefix(0)  # Gaps invalidate this lane for the full process lifetime.
        prefix(2,True)
        pp(0x123,(1<<63)+2,0,0,consumer.value,0)
        prefix(0,True)  # Duplicate endpoint.
        enter(0x123,1,1,0,consumer.value,1)
        prefix(1,member=1)
        enter(0x123,2,1,0,consumer.value,0)
        prefix(0,member=1)
        return
    cold=int(backend=="hip" or profile in ("lazy","production-lazy"))
    if cold:
        assert record(event,None)==0 and wait(consumer,event,0)==0
        enter(0x123,10,0,0,consumer.value,1)
    assert record(event,None)==0 and wait(consumer,event,0)==0
    enter(0x123,11,0,0,consumer.value,1)
    assert request("STATS")==["STATS",str(1+cold),str(1+cold),str(1+cold),"1","0","0"]
    state=request("QUERY 123 11 0")
    assert state[:2]==["STATE","pending"] and int(state[2])>0, state
    gen=state[2]
    mock.ready_now()
    assert request("QUERY 123 11 "+gen)==["STATE","ready",gen]
    assert record(event,None)==0
    assert request("QUERY 123 11 "+gen)==["STATE","stale",gen]
    assert mock.direct_queries()==2 and mock.scope_reads()==(0 if backend=="hip" else 2)
    assert mock.record_calls()==2+cold
    if backend=="hip":
        assert mock.device_sets()==2 and mock.hip_device_reads()==2
        assert wait(consumer,event,0)==0
        enter(0x123,12,0,0,consumer.value,1)
        assert f("hipDeviceReset",[])()==0
        assert request("QUERY 123 12 0")==["STATE","unsupported","0"]
        assert mock.direct_queries()==2
    assert request("STATS")==["STATS",str(2+cold),str(1+cold+(backend=="hip")),
                              str(1+cold+(backend=="hip")),str(1+(backend=="hip")),
                              str(3+(backend=="hip")),"2"]

def parent(backend, shim, profile):
    code=r"""
      #include <atomic>
      static std::atomic<int> calls{},scopes{},records{},ready{},sets{},hip_reads{};
      static thread_local int active_device=-1;
      extern "C" {
      int ready_now(){ready=1;return 0;}
      int direct_queries(){return calls.load();}
      int scope_reads(){return scopes.load();}
      int record_calls(){return records.load();}
      int cuCtxGetCurrent(void** p){++scopes;*p=(void*)0x91;return 0;}
      int cuCtxGetDevice(int* p){*p=0;return 0;}
      int cuCtxPushCurrent_v2(void* p){return p==(void*)0x91 ? 0: 1;}
      int cuCtxPopCurrent_v2(void** p){*p=(void*)0x91;return 0;}
      int cuEventQuery(void* p){++calls;return p==(void*)0x100 && ready ? 0 : 600;}
      int hipCtxGetCurrent(void** p){++scopes;*p=nullptr;return 0;}
      int hipStreamGetCtx(void* stream,void** p){++scopes;*p=nullptr;return 201;}
      int hipStreamGetDevice(void*,int* dev){++hip_reads;*dev=0;return 0;}
      int hipGetDevice(int* p){++hip_reads;*p=0;return 0;}
      int hipSetDevice(int dev){++sets;active_device=dev;return dev==0 ? 0 : 101;}
      int hipEventQuery(void* p){return active_device==0 ? cuEventQuery(p) : 400;}
      int hipDeviceReset(){active_device=-1;return 0;}
      int device_sets(){return sets.load();}
      int hip_device_reads(){return hip_reads.load();}
      #define RT(P) \
      int P##EventCreateWithFlags(void** p,unsigned){*p=(void*)0x100;return 0;} \
      int P##StreamCreateWithPriority(void** p,unsigned,int){*p=(void*)0x120;return 0;} \
      int P##EventRecord(void*,void*){++records;return 0;} \
      int P##StreamWaitEvent(void*,void*,unsigned){return 0;}
      RT(cuda)
      RT(hip)
      }
    """
    with tempfile.TemporaryDirectory(prefix="passive-") as t:
        tmp=Path(t); fake=tmp/"libcuda.so.1"
        subprocess.run(["c++","-shared","-fPIC","-x","c++","-","-o",str(fake)],input=code,text=True,check=True)
        env={**os.environ,"LD_PRELOAD":str(shim.resolve()),"LD_LIBRARY_PATH":os.pathsep.join([str(tmp),os.environ.get("LD_LIBRARY_PATH","")]).rstrip(os.pathsep),
             "CCLD_HANDOFF_DIR":t,"CCLD_HANDOFF_STATS_DIR":t,"RANK":"4"}
        subprocess.run([sys.executable,__file__,backend,str(fake),"--child","--profile",profile],env=env,check=True)
        files=list(tmp.glob("rank-4-*.stats"))
        cold=int(backend=="hip" or profile in ("lazy","production-lazy"))
        hip=int(backend=="hip")
        assert len(files)==1 and files[0].read_text().strip()==(
            f"STATS {2+cold} {1+cold+hip} {1+cold+hip} {1+hip} {3+hip} 2")
        detail=json.loads(Path(str(files[0])+".details.json").read_text())
        if profile in ("production","production-lazy"):
            assert detail["diagnostic_counters_enabled"] is False and detail["actually_queried"]==2
            assert detail["shadow_queries"]==detail["mixed_shadow_queries"]==0
            assert detail["wait_edges_dropped"]==detail["wait_edges"]==0
            assert "enter_outcome" not in detail
        else:
            assert detail["event_creates"]==detail["stream_creates"]==1
            assert detail["context_reads"]==(0 if hip else 2)
            assert detail["device_reads"]==detail["actually_queried"]==2
            assert sum(detail["enter_outcome"].values())==detail["enters"]==1+cold+hip
            assert detail["enter_outcome"]["bound"]==1+hip
            if cold: assert detail["first_cold_entry_ordinals"]==[1]
        with tempfile.TemporaryDirectory(prefix="prefix-") as root:
            prefix_env={**env,"CCLD_HANDOFF_ADMISSION":"1",
                        "CCLD_HANDOFF_TRANSPARENT_WAITS":"1","CCLD_HANDOFF_KEEP_COLLECTIVE_WAIT":"1","CCLD_HANDOFF_DIR":root,
                        "CCLD_HANDOFF_STATS_DIR":root}
            subprocess.run([sys.executable,__file__,backend,str(fake),"--child","--admission",
                            "--profile",profile],env=prefix_env,check=True)
        if os.getenv("CCLD_DP_READER"):
            print(backend,"PASS: shared DP page, mismatch all eight fields, live, complete, slot reuse, discard")
        print(backend,"PASS: lifecycle, terminal and invalid tickets, single-dispatch isolation, separate native admission prefixes, invalidation, member isolation")
        print(backend,"PASS: real ELF interposition, created scope, ordered socket queries, stale suppression, zero healthy queries, atexit receipt")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("backend",choices=["cuda","hip"]); p.add_argument("file",type=Path)
    p.add_argument("--child",action="store_true")
    p.add_argument("--profile",choices=["diagnostic","production","lazy","production-lazy"],default="diagnostic")
    p.add_argument("--admission",action="store_true")
    args=p.parse_args()
    if args.child:
        child(args.backend,args.file,args.profile,args.admission)
    else:
        parent(args.backend,args.file,args.profile)
