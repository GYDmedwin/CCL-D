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

def child(backend, fake, profile):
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
    cold=int(backend=="hip" or profile in ("lazy","production-lazy"))
    if cold:
        assert record(event,None)==0 and wait(consumer,event,0)==0
        enter(0x123,10,0,0,consumer.value,1)
    assert record(event,None)==0 and wait(consumer,event,0)==0
    enter(0x123,11,0,0,consumer.value,1)
    path=Path(os.environ["CCLD_HANDOFF_DIR"])/"0000000000000123-0.sock"
    def request(msg):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(2)
            sock.connect(str(path)); sock.sendall((msg+"\n").encode())
            return sock.recv(256).decode().split()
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
        env={**os.environ,"LD_PRELOAD":str(shim.resolve()),"LD_LIBRARY_PATH":str(tmp),
             "CCLD_HANDOFF_DIR":t,"CCLD_HANDOFF_STATS_DIR":t,"RANK":"4"}
        subprocess.run([sys.executable,__file__,backend,str(fake),"--child","--profile",profile],env=env,check=True)
        files=list(tmp.glob("rank-4-*.stats"))
        cold=int(backend=="hip" or profile in ("lazy","production-lazy"))
        hip=int(backend=="hip")
        assert len(files)==1 and files[0].read_text().strip()==(
            f"STATS {2+cold} {1+cold+hip} {1+cold+hip} {1+hip} {3+hip} 2")
        detail=json.loads(Path(str(files[0])+".details.json").read_text())
        if profile in ("production","production-lazy"):
            assert detail=={"diagnostic_counters_enabled":False,"actually_queried":2}
        else:
            assert detail["event_creates"]==detail["stream_creates"]==1
            assert detail["context_reads"]==(0 if hip else 2)
            assert detail["device_reads"]==detail["actually_queried"]==2
            assert sum(detail["enter_outcome"].values())==detail["enters"]==1+cold+hip
            assert detail["enter_outcome"]["bound"]==1+hip
            if cold: assert detail["first_cold_entry_ordinals"]==[1]
        print(backend,"PASS: real ELF interposition, created scope, ordered socket queries, stale suppression, zero healthy queries, atexit receipt")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("backend",choices=["cuda","hip"]); p.add_argument("file",type=Path)
    p.add_argument("--child",action="store_true")
    p.add_argument("--profile",choices=["diagnostic","production","lazy","production-lazy"],default="diagnostic")
    args=p.parse_args()
    (child if args.child else parent)(args.backend,args.file,args.profile)
