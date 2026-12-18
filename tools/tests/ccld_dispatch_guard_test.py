"""Compile the actual planner guard snippets with an unsupported-function lookup.

The RCCL headers define the real unsigned bit field. A failed lookup must
not modify a device function index or append a work batch.
"""
import re,subprocess,tempfile,sys
from pathlib import Path
root=Path(sys.argv[1])
src=(root/'src/enqueue.cc').read_text()
field=re.search(r'uint32_t devFuncId:\d+;', (root/'src/include/comm.h').read_text())[0]
coll=src.split('NCCLCHECK(getAlgoInfo(comm, &agg, collNetSupport, nvlsSupport, nTasksPerChannel, simInfo));',1)[1].split('      int isCollnet=0, isNvls=0;',1)[0]
p2p='    int funcIdx ='+src.split('    int funcIdx =',1)[1].split('    // Add proxy ops.',1)[0]
head=r"""
#include <cstdint>
#include <cstdio>
using ncclResult_t=int;
constexpr int ncclInvalidUsage=1, ncclNumDevRedOps=5,ncclNumTypes=12,NCCL_NUM_ALGORITHMS=7,NCCL_NUM_PROTOCOLS=3;
int answer,changes;
constexpr int ncclFuncAllReduce = 1;
int ncclDevFuncId(int,int,int,int,int,int,int){return answer;}
template<typename T> bool rcclIsArchSupportedForFunc(T*,const char*){return true;}
int ncclDevFuncId_P2p(){return answer;}
template<typename... T> void addWorkBatchToPlan(T...){changes++;}
#define WARN(...) do{}while(0)
struct Agg {int func=1;struct {int op=0;}opDev;int datatype=7,algorithm=0,protocol=0,pipeline=0;void* acc=nullptr;FIELD};
struct Device {int funcindex=42;};
struct Comm {Device* devComm;const char* archName="gfx936";};
Comm one;Device device;
int before,after;
ncclResult_t coll(){
 Comm* comm=&one;
 Agg agg;
 agg.devFuncId=99;
 before=comm->devComm->funcindex;
 BLOCK_COLL
 after=agg.devFuncId;
 return 0;
}
ncclResult_t p2p(){
 int comm=0,plan=0,channelId=0,ncclDevWorkTypeP2p=0,workOffset=0,p2pRound=0,batchP2P=0;
 BLOCK_P2P
 return 0;
}
int main(){
 one.devComm=&device;
 int bad=0;
 for(int id : {-1,-2,-128,0,7,32767}){
  answer=id;changes=0;device.funcindex=42;after=-99;
  int a=coll(),b=p2p();
  bool ok=id<0 ? a==ncclInvalidUsage && b==ncclInvalidUsage && changes==0 && device.funcindex==42 :
    a==0 && b==0 && changes==1 && after==id && device.funcindex!=42;
  printf("lookup %d %s result %d %d work %d index %d\n",id,ok?"PASS":"FAIL",a,b,changes,device.funcindex);
  bad+=!ok;
 }
 return bad?1:0;
}
"""
head='#include <initializer_list>\n'+head.replace('FIELD',field).replace('BLOCK_COLL',coll).replace('BLOCK_P2P',p2p)
with tempfile.TemporaryDirectory() as t:
 p=Path(t);(p/'dispatch.cc').write_text(head)
 subprocess.run(['c++','-std=c++17','-O2','-Wall','-Wextra',str(p/'dispatch.cc'),'-o',str(p/'dispatch')],check=True,stderr=subprocess.PIPE)
 sys.exit(subprocess.call([str(p/'dispatch')]))
