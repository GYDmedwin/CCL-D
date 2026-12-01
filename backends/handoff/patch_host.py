"""Emit a private host TU from a frozen NCCL or hipified RCCL ccld.cc."""
import argparse
from pathlib import Path
import re

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
source = args.source.read_text()
decl = """
// Optional passive observer, provided only by the explicitly preloaded training sidecar.
extern "C" __attribute__((weak, visibility("default"))) void
ccldPassiveEnter(uint64_t, uint64_t, int, int, uintptr_t, int);
extern "C" __attribute__((weak, visibility("default"))) void ccldPassiveDiscard(uint64_t, uint64_t);
"""
a = source.index("uint64_t ccldEnter(")
b = source.index("void ccldDiscardGroupedTask(", a)
head, body, tail = source[:a], source[a:b], source[b:]
if "pending.publish(seq, start)" not in body:
    raise ValueError("Unrecognized host probe")
call = ("if (ccldPassiveEnter) ccldPassiveEnter(comm->commHash, seq, comm->rank, "
        "comm->cudaDev, reinterpret_cast<uintptr_t>(info->stream), ")
body, n1 = re.subn(r"if \(!valid\) return seq;", "if (!valid) { "+call+"0); return seq; }", body)
body, n2 = re.subn(r"(if \(!\w+->pending\.publish\(seq, start\)\) \{\n)", r"\1    "+call+"0);\n", body)
body, n3 = re.subn(r"(  )(?=ccldLogEnteredSlim\(|ccldWriteEntered\(|CcldLogEvent entered =)",
                   r"\1"+call+"1);\n  ", body)
tail, n4 = re.subn(r"^(void ccldDiscardGroupedTask\([^\n]+\) \{\n)", r"\1  if (ccldPassiveDiscard) ccldPassiveDiscard(comm->commHash, seq);\n", tail, count=1)
if (n1,n2,n3,n4) != (1,1,1,1):
    raise ValueError(f"Unexpected hook locations: {(n1,n2,n3,n4)}")
with args.output.open("x") as f:
    f.write(head + decl + body + tail)
