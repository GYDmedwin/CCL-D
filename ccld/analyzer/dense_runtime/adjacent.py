"""Adjacent stalled senders can conceal a directed wait inside the pair."""
from ccld.analyzer.ccld_analyze import count_score

def adjacent(x,counts,score,inherited,ready,proof_at,gap):
    if not score or len(counts)<4 or any(v is None or v<0 for v in counts.values()):return
    stalled={k for k,v in counts.items() if v==0}
    if len(stalled)!=2 or inherited not in stalled or ready!=set(counts)-{inherited}:return
    other,=stalled-{inherited}
    # All unblocked inputs must be attested, and the alleged device-side
    # stall must have a stable history *after* the ready receipt.
    snaps=x.history.get(other,())
    if len(snaps)<3:return
    for v in list(snaps)[-3:]:
        if v['mono_ns']<=proof_at[other] or count_score(v,None)!=0 or not v.get('wait_probe'):return
        if any(ch.get(k)!=0 for ch in v['channels'] for k in ('wait_credit_spins','wait_data_spins')):return
    # With two adjacent halted sends, only the outside successor can
    # accumulate data waits. The internal cut is not observable there.
    maps={k:{c['id']:c for c in v['channels']} for k,v in x.last.items()}
    visible=set()
    for cid in maps[inherited]:
        if all(maps[r][cid]['ring_next'] not in stalled for r in stalled):return
        for r in stalled:
            nxt=maps[r][cid]['ring_next']
            if nxt in stalled:continue
            if maps[nxt][cid]['wait_data_spins']<=0:return
            visible.add(r)
    if not visible or any(score[str(r)] - max(score[str(j)] for j in counts if j not in stalled)<gap for r in visible):return
    return other
