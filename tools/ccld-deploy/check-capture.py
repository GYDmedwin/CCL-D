"""Check sealed (not active) CCL-D telemetry. Counts refer to rank records."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import rolling
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ccld.tools.decode_async_wait import WaitDecoder
from ccld.tools.decode_ccld_binary import CHANNEL_FIELDS

def binary(path):
    with path.open("rb") as source:
        while block := source.read(rolling.SIZE):
            if len(block) != rolling.SIZE:
                raise ValueError(f"Truncated record in {path}")
            yield block

def audit(root):
    events, profiles = Counter(), Counter()
    identities = defaultdict(dict)
    counts = Counter()
    def consume(blocks):
        decoder = WaitDecoder(defer_channels=True)
        for raw in blocks:
            record = decoder.consume(raw)
            if record is None:
                continue
            event = record["event"]
            events[event] += 1
            if event == "comm_init":
                comm = record["comm_hash"]
                identities[comm][record["rank"]] = record.get("global_rank")
            if event != "complete":
                continue
            profile = "/".join(str(record.get(x, "-")) for x in ("op", "algorithm", "protocol"))
            profiles[profile] += 1
            if record.get("wait_probe") or record.get("tree_wait_probe"):
                counts["directional"] += 1
            if "channels" in record:
                counts["with_channels"] += 1
                if any(tx or rx for _, _, tx, rx, *_ in CHANNEL_FIELDS.iter_unpack(record["channels"].payload)):
                    counts["with_progress"] += 1
        decoder.finish()
    nodes = list((root/"rolling").glob("node-*/recent.sqlite"))
    if nodes:
        with ExitStack() as stack:
            dbs, cuts, world, reports = rolling.readers(root, len(nodes), stack)
            counts["source_drops"] = sum(x["source_drops"] for x in reports)
            counts["trimmed_stream_keys"] = sum(int(v > 0) for v in cuts.values())
            for db in dbs:
                for comm in world:
                    consume(rolling.stream(db, comm, cuts))
    else:
        for p in sorted(root.rglob("*.ccldbin")):
            consume(binary(p))
    if not identities or not events["complete"]:
        raise ValueError("No closed communicator traffic found")
    mapped = sorted({i for group in identities.values() for i in group.values() if i is not None})
    conflicts = sum(len(group) != len(set(group.values())) or None in group.values()
                    for group in identities.values())
    return dict(events=dict(events), complete_by_profile=dict(profiles), metrics=dict(counts),
                groups=len(identities), global_ranks=mapped, groups_with_unknown_or_duplicate_ranks=conflicts)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Finished CCLD_RUN or a binary trace directory")
    args = parser.parse_args()
    print(json.dumps(audit(args.root.resolve()),sort_keys=True,indent=2))
