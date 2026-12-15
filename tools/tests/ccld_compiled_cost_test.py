"""Exercise the real RCCL planner with sparse simulated device dispatch tables."""
import subprocess
import tempfile
from pathlib import Path

src = (Path(__file__).resolve().parents[2] / "src/enqueue.cc").read_text()
guard = src[src.index("static bool compiledCollective("):src.index("static ncclResult_t updateCollCostTable(")]
pick = src[src.index("  float minTime = ", src.index("static ncclResult_t topoGetAlgoInfo(")):]
pick = pick[:pick.index("  if (comm->rank == 0) INFO")]
program = r"""
#include <cassert>
#include <cstddef>
constexpr int NCCL_ALGO_RING=1, NCCL_ALGO_TREE=0, NCCL_NUM_ALGORITHMS=6;
constexpr int NCCL_PROTO_SIMPLE=2, NCCL_NUM_PROTOCOLS=3;
constexpr int NCCL_ALGO_PROTO_IGNORE=-1, NCCL_ALGO_UNDEF=-1, NCCL_PROTO_UNDEF=-1;
constexpr int ncclFuncAllReduce=0, ncclFuncAllToAllPivot=1, ncclInvalidUsage=5;
struct ncclTaskColl {
  int func=0, datatype=0, algorithm=-1, protocol=-1;
  struct { int op=0; } opDev;
};
struct Comm { int bandwidths[2][6][3]={}; };
float table[6][3];
bool forced=false;
int ids[2][3];
int ncclDevFuncId(int,int,int,int a,int p) {
  assert(a>=0 && a<2 && p>=0 && p<3);
  return ids[a][p];
}
const char* ncclGetEnv(const char*) { return forced ? "Tree" : nullptr; }
#define WARN(...) do{}while(0)
GUARD
int choose(Comm* comm, ncclTaskColl* info, int backupAlgo=-1, int backupProto=-1) {
  float backupTime=9;
  PICK
  return time >= 0 ? 0 : 1;
}
int main(){
  Comm c;
  ncclTaskColl x;
  for (auto &row:table) for (auto &v:row) v=-1;
  for (auto &row:ids) for (auto &v:row) v=-1;
  table[0][0]=1; table[1][2]=4; table[4][1]=0;
  assert(choose(&c,&x)==ncclInvalidUsage);
  ids[1][2]=0;
  assert(choose(&c,&x)==0 && x.algorithm==1 && x.protocol==2);
  ids[0][0]=3;
  assert(choose(&c,&x)==0 && x.algorithm==0 && x.protocol==0);
  ids[0][0]=-1; table[1][2]=-1;
  forced=true;
  assert(choose(&c,&x,1,2)==ncclInvalidUsage);
  forced=false;
  assert(choose(&c,&x,1,2)==0 && x.algorithm==1 && x.protocol==2);
  assert(!compiledCollective(&x,0,-1) && !compiledCollective(&x,1,3));
  x.func=ncclFuncAllToAllPivot;
  assert(!compiledCollective(&x,0,0) && !compiledCollective(&x,1,0));
}
""".replace("GUARD",guard).replace("PICK",pick)
with tempfile.TemporaryDirectory() as temp:
    exe = Path(temp)/"planner"
    subprocess.run(["c++","-std=c++14","-O2","-Wall","-Werror","-x","c++","-","-o",str(exe)],
                   text=True,input=program,check=True)
    subprocess.run([str(exe)],check=True)
print("compiled kernel filtering and explicit constraints passed")
