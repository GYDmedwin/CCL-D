"""Training qualification only. Preserve long dwell and candidate checks for post-run explanation."""
import json
from pathlib import Path
import socket
import time


def install(run, board_type, agent_type, min_ms=250):
    windows, checks = [], []
    omitted = [0, 0]
    def retain(rows, index, entry):
        if len(rows) < 16384:
            rows.append(entry)
        else:
            omitted[index] += 1
    complete = board_type.complete
    def trace_complete(board, site, now, started):
        if now-started >= min_ms*1_000_000:
            state = board.active.get(site)
            step,slot = board.registry.position(site)
            history = board.baseline.get((site.comm,site.rank,slot), ())
            retain(windows,0,dict(comm=site.comm,op=site.op,rank=site.rank,step=step,slot=slot,
                                   started_ns=started,completed_ns=now,eligible=state.probe_eligible if state else None,
                                   head_since=state.head_since if state else None,progress_ns=state.progress if state else None,
                                   samples=len(history),limit_ns=board.threshold(site),cold_ns=board.cold_hang_ns))
        return complete(board,site,now,started)
    board_type.complete = trace_complete

    diagnose = agent_type.diagnose
    async def trace_diagnose(agent, group, origin, progress):
        step,slot = agent.board.registry.position(origin)
        before = agent.notice_journal.end
        started = time.monotonic_ns()
        await diagnose(agent,group,origin,progress)
        retain(checks,1,dict(comm=origin.comm,op=origin.op,rank=origin.rank,step=step,slot=slot,
                              progress_ns=progress,probe_started_ns=started,
                              notices_before=before,notices_after=agent.notice_journal.end))
    agent_type.diagnose = trace_diagnose

    def save():
        path = Path(run)/f"phase-candidate-audit-{socket.gethostname()}.json"
        path.write_text(json.dumps(dict(min_ms=min_ms,windows=windows,checks=checks,omitted=omitted))+"\n")
    # multiprocessing can bypass Python's atexit via os._exit.
    from multiprocessing.util import Finalize
    Finalize(None,save,exitpriority=10)
