"""Lend idle rolling workers to one busy owner without splitting its state.

Only parts from sealed inputs are eligible. Metadata, partial pairs, committed
cursors and every call to LiveAnalysis.add/evaluate stay with the domain
owner. A helper streams at most one bounded message at a time. It has no
power to mark a source read, acknowledge it, or emit a diagnosis.
"""
import zlib

from rolling import require


def plan(parts, locked_owner=None):
    """Distribute independent source blocks. Preserve order on every lane."""
    owners = len(parts)
    # The domain owner can consume validated peer matrices in native
    # batches. Sending expanded per-edge objects back defeats this path.
    if owners < 2 or any(k.endswith('/a2a') for rows in parts for _, blocks in rows for k,_,_ in blocks):
        return {}
    # No spare decoder on a saturated pool. Most normal TP/DP jobs exit here.
    idle = [j for j, rows in enumerate(parts) if not any(m or p for m, p in rows)]
    if not idle or len(idle) == owners:
        return {}

    def weight(j):
        return sum(len(p) for m, p in parts[j])
    owner = max((j for j in range(owners) if j not in idle), key=weight)
    if locked_owner is not None and locked_owner != owner:
        return {}
    sources = [(i, p) for i, (_, p) in enumerate(parts[owner]) if p]
    # Avoid a second IPC transfer for small inputs. Limit the number of
    # live streams and include the owner as a decoding lane.
    n = min(4, len(idle), len(sources) - 1, weight(owner) // 32)
    if n < 1:
        return {}
    schedule = {owner: ('merge', {})}
    for k, (i, p) in enumerate(sources):
        lane = k % (n + 1)
        if lane:
            helper = idle[lane - 1]
            schedule.setdefault(helper, ('expand', []))[1].append((i, p))
            schedule[owner][1][i] = helper
    return schedule


def expand(send, token, tasks, floors, progress=None):
    """Speculate only on closed chunks. Reject all or none of each chunk.

    A wait record or a V2 fragment may span calls. A speculative decoder
    never inherits or publishes state. If the independent parse cannot
    close, request a replay through the original stateful decoder.
    """
    from ccld.tools.decode_async_wait import WaitDecoder
    from follow import _decode
    for source, parts in tasks:
        i = 0
        while i < len(parts):
            start = i
            events, count = [], 0
            decoder = WaitDecoder(defer_channels=True)
            try:
                # At most one additional storage part after the watermark.
                # Stop on part boundaries, never split a compact record.
                while i < len(parts) and count < 256 and i-start < 128:
                    count += _decode(decoder, (), (parts[i],), floors, (), events.append)
                    i += 1
                if decoder.pending or decoder.fragments:
                    events = None
            except (ValueError, zlib.error):
                # A preceding cut can supply a missing half. The owner must
                # re-run validation itself. Corruption will still fail there.
                i += 1
                events = None
            send.send((token, source, start, i, count, events))
            if progress:
                progress(i - start)


def merge(engine, decoders, blocks, floors, anchors, lanes, token, schedule, progress=None):
    """Fold in original node, metadata and retention-part order."""
    from follow import consume
    total = assisted = replayed = 0
    for i, (meta, parts) in enumerate(blocks):
        decoder = decoders[i]
        if i not in schedule:
            if meta or parts:
                total += consume(engine, decoder, meta, parts, floors, anchors, i)
                if progress:
                    progress(len(parts) + len(meta))
            continue
        begin = [r for r in meta if r[0] == 1]
        end = [r for r in meta if r[0] != 1]
        if begin:
            total += consume(engine, decoder, begin, (), floors, anchors, i)
        start = 0
        while start < len(parts):
            stamp, source, lo, hi, count, events = lanes[schedule[i]].recv()
            require((stamp, source, lo) == (token, i, start) and lo < hi <= len(parts),
                    "Out-of-order parallel decode reply")
            if events is None or decoder.pending or decoder.fragments:
                total += consume(engine, decoder, (), parts[lo:hi], floors, anchors, i)
                replayed += 1
            else:
                for event in events:
                    engine.add(event)
                total += count
                assisted += count
            if progress:
                progress(hi - start)
            start = hi
        if end:
            total += consume(engine, decoder, end, (), floors, anchors, i)
    return total, assisted, replayed
