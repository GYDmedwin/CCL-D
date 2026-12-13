"""Collect actual communicator telemetry and sample DP shadow generations on each node."""

import argparse
import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import time

from placement import ranked_groups, armed_placement, tag
from audit_node import main_loop
from ccld.tools.pathvector.passive_relay import decode


class Journal:
    def __init__(self, path):
        self.path = path
        self.offset = 0

    def raw(self):
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            return
        with stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    return
                self.offset += len(line)
                yield line

    def read(self):
        for line in self.raw():
            yield json.loads(line)


def key(row):
    return row["comm_hash"], row["op_count"], row["rank"]


async def query(directory, identity, generation):
    comm, op, rank = identity
    endpoint = directory / f"{comm}-{rank}.sock"
    reader, writer = await asyncio.open_unix_connection(str(endpoint), limit=160)
    try:
        writer.write(f"QUERY_SHADOW {comm} {op} {generation}\n".encode())
        await writer.drain()
        return decode(await reader.readline())
    finally:
        writer.close()


async def frontier(directory, comm, member, pp):
    reader, writer = await asyncio.open_unix_connection(str(directory / f"{comm}-{member}.sock"), limit=160)
    try:
        verb = "PP_PREFIX" if pp else "ADMISSION"
        writer.write(f"{verb} {comm} {member}\n".encode("ascii"))
        await writer.drain()
        verb, seq = (await reader.readline()).decode("ascii").split()
        if verb == "ADMISSION" and 0 < int(seq) < (1 << 63):
            return int(seq)
    finally:
        writer.close()
        await writer.wait_closed()


async def samples(path, out, handoff):
    source, active = Journal(path), {}
    markers = {(tag("dp", members), len(members)) for members in ranked_groups(armed_placement())["dp"]}
    groups = set()
    tp_markers = {(tag("tp",m), len(m)) for m in ranked_groups(armed_placement())["tp"]}
    tp=set()
    candidates={}
    verify = os.environ.get("CCLD_HANDOFF_ADMISSION") == "1"
    local = {}
    last_poll = {}
    prefix = {}
    last_entry = {}
    pp_lanes = set()
    with out.open("x", buffering=1) as output:
        async def check(comm, member):
            begin = time.monotonic_ns()
            try:
                n = await asyncio.wait_for(frontier(handoff, comm, member, (comm,member) in pp_lanes), .050)
            except (OSError, ValueError, asyncio.TimeoutError):
                return
            if n:
                output.write(json.dumps(dict(key=(comm,n,member), state="admission",
                                             query_begin_ns=begin,ns=time.monotonic_ns()))+"\n")

        async def sample(identity, generation):
            try:
                query_begin = time.monotonic_ns()
                state, generation = await asyncio.wait_for(query(handoff, identity, generation), .075)
            except (OSError, TimeoutError):
                return
            if state in ("pending", "ready"):
                active[identity] = generation
                print(json.dumps(dict(key=identity, state=state, generation=generation, ns=time.monotonic_ns(), query_begin_ns=query_begin)),
                      file=output, flush=True)
        while True:
            for row in source.read():
                if verify and row["event"] == "entered" and row.get("native_p2p"):
                    lane = row["comm_hash"], row["rank"]
                    pp_lanes.add(lane)
                    last_entry[lane] = row["receipt_ns"]
                if row["event"] == "entered" and row["op"] == "AllReduce":
                    if verify:
                        lane = row["comm_hash"], row["rank"]
                        local.setdefault(lane[0], set()).add(lane[1])
                        prefix[lane] = row["op_count"]
                        last_entry[lane] = row["receipt_ns"]
                    if row["datatype"]=="ncclFloat32" and (row["count"],row["world_size"]) in tp_markers:
                        tp.add(row["comm_hash"])
                    elif row["comm_hash"] in tp:
                        candidates[key(row)]=row["receipt_ns"]
                    elif row["datatype"]=="ncclFloat32" and (row["count"],row["world_size"]) in markers:
                        groups.add((row["comm_hash"],row["rank"]))
                    elif (row["comm_hash"],row["rank"]) in groups and row["count"] > 1_000_000:
                        active[key(row)] = 0
                elif row["event"] == "complete":
                    active.pop(key(row), None)
                    candidates.pop(key(row),None)
            now=time.monotonic_ns()
            for ident,start in list(candidates.items()):
                if now-start>=100_000_000:
                    active[ident]=0
                    del candidates[ident]
            checks = set()
            if verify:
                # TP members are local. Query only the missing lanes in a long
                # operation. DP spans nodes, so also cover a fully silent node.
                for comm, n, member in active:
                    if comm in tp:
                        for i in local[comm]:
                            if prefix[comm,i] == n-1:
                                checks.add((comm,i))
                for lane in groups | pp_lanes:
                    if now-last_entry.get(lane,now) >= 80_000_000 and now-last_poll.get(lane,0) >= 65_000_000:
                        checks.add(lane)
                        last_poll[lane]=now
            if active or checks:
                await asyncio.gather(*(sample(identity, generation) for identity, generation in tuple(active.items())),
                                     *(check(c,i) for c,i in checks))
            await asyncio.sleep(.04)


async def run(socket, output, phase, handoff):
    probe = asyncio.create_task(samples(output, phase, handoff))
    try:
        await main_loop(socket, output)
    finally:
        probe.cancel()
        with suppress(asyncio.CancelledError):
            await probe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", type=Path)
    parser.add_argument("handoff", type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.socket, args.output, args.phase, args.handoff))
