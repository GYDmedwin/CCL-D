"""Exercise the actual DTK 26.10 dispatch lookup with sparse device tables.

RCCL 2.27 includes accumulation and pipeline in its lookup key. In particular
a missing fused variant must not accidentally select the plain kernel.
"""
from pathlib import Path
import subprocess
import tempfile

header = (Path(__file__).resolve().parents[2] / "src/include/device.h").read_text()
key = header[header.index("#define RCCL_FUNC_ID_MASK"):header.index("struct ncclConnInfo {")]
lookup = header[header.index("inline int ncclDevFuncId("):header.index("inline int ncclDevFuncId_P2p()")]
program = """
#include <cassert>
#include <cstdint>
#include <unordered_map>
#define WARN(...) do{}while(0)
constexpr int ncclFuncBroadcast=0, ncclFuncSendRecv=5, ncclFuncAllToAllPivot=8;
std::unordered_map<uint64_t, int> ncclDevFuncNameToId;
""" + key + lookup + """
int main(){
  // AllReduce, Ring, Simple, Sum, bf16
  const uint64_t k=4u|(1u<<4)|(2u<<8)|(9u<<16);
  auto &table = ncclDevFuncNameToId;
  table[k]=0;
  assert(ncclDevFuncId(4,0,9,1,2,0,0)==0);
  assert(ncclDevFuncId(4,0,9,1,2,1,0)<0);
  assert(ncclDevFuncId(4,0,9,1,2,0,1)<0);
  assert(ncclDevFuncId(4,0,9,1,2,1,1)<0);
  assert(ncclDevFuncId(4,0,9,0,2)<0);
  assert(ncclDevFuncId(4,0,9,1,0)<0);
  assert(ncclDevFuncId(4,0,9,6,2)<0);
  table[k|(1u<<20)]=10;
  table[k|(1u<<24)]=20;
  table[k|(1u<<20)|(1u<<24)]=30;
  assert(ncclDevFuncId(4,0,9,1,2,1,0)==10);
  assert(ncclDevFuncId(4,0,9,1,2,0,1)==20);
  assert(ncclDevFuncId(4,0,9,1,2,1,1)==30);
  table[5]=40;
  table[2u<<8]=50;
  assert(ncclDevFuncId(5,-1,-1,-1,-1)==40);
  assert(ncclDevFuncId(0,1,3,1,2)==50);
  assert(ncclDevFuncId(0,1,3,1,0)<0);
  assert(table.size()==6);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    binary = Path(tmp)/"sparse"
    subprocess.run(["c++","-std=c++17","-x","c++","-","-o",str(binary)],input=program,text=True,check=True)
    subprocess.run([str(binary)],check=True)
print("RCCL 2.27 sparse dispatch passed")
