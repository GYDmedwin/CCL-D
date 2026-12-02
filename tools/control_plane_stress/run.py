import argparse,asyncio,collections,json,os,secrets,shutil,signal,sys,time
from pathlib import Path
from common import *


async def pause_test_shard(process, directory, start, offsets):
    """Stall a child that serves 16 fixtures while the clock process keeps running."""
    receipts = []
    for offset in offsets:
        await asyncio.sleep(max(0, start + offset - time.monotonic()))
        measured_start = time.monotonic()
        process.send_signal(signal.SIGSTOP)
        try:
            await asyncio.sleep(4.35)
        finally:
            process.send_signal(signal.SIGCONT)
        receipts.append(dict(planned_offset_s=offset, actual_begin_rel_s=measured_start-start,
                             actual_paused_s=time.monotonic()-measured_start, node_indices=[32,47]))
        put(directory / 'forced-full-pauses.json', receipts)


async def main(d,sec,runtime):
    d.mkdir(mode=0o700,parents=True,exist_ok=False);put(d/'config.json',dict(seconds=sec,nodes=NODES,world=WORLD,ops_per_rank_s=HZ,summary_poll_s=.010,physical_scope_backend='native'))
    shutil.copyfile(runtime/'manifest.json',d/'manifest.json')
    procs={};env=dict(os.environ,PYTHONPATH=str(runtime),CCLD_PULL_TOKEN=secrets.token_hex(32),PYTHONDONTWRITEBYTECODE='1')
    async def child(name,script,*argv):
        with (d/(name+'.log')).open('w') as out:
            procs[name]=await asyncio.create_subprocess_exec(sys.executable,str(ROOT/script),*argv,env=env,stdout=out,stderr=out)
    pause_task = None
    try:
        for idx in range(4):await child(f'servers-{idx}','services.py','data',str(d),'--index',str(idx))
        await child('clock-servers','services.py','clock',str(d))
        await child('clock-observer','observer.py','clock',str(d));await child('data-observer','observer.py','data',str(d))
        async def await_or_crash(paths,timeout):
            end=time.monotonic()+timeout
            while not all(p.is_file() for p in paths):
                for n,p in procs.items():
                    if p.returncode not in (None,0):raise RuntimeError(f'{n}: exit {p.returncode}; inspect {d / (n+".log")}')
                if time.monotonic()>end:raise TimeoutError([str(p) for p in paths if not p.exists()])
                await asyncio.sleep(.15)
        await await_or_crash([d/'clock-observer-ready.json',d/'data-observer-ready.json'],35)
        start = time.monotonic() + 2
        put(d/'begin.json',dict(start=start,seconds=sec))
        if sec >= 300:
            offsets = (int(sec * .51), int(sec * .77))
            pause_task = asyncio.create_task(pause_test_shard(procs['servers-2'], d, start, offsets))
        await await_or_crash([d/'clock-observer.json',d/'data-observer.json'],sec+55)
        if pause_task:
            await pause_task
        put(d/'shutdown.json',{})
        exits={k:await p.wait() for k,p in procs.items()}
        data=get(d/'data-observer.json');clock=get(d/'clock-observer.json');stats=collections.Counter();nstalls=0
        for i in range(4):
            evidence=get(d/f'data-result-{i}.json');stats.update(evidence['stats']);nstalls+=evidence['stalls']
        events=[json.loads(line.split(' ',1)[1]) for line in (d/'data-observer.log').read_text().splitlines() if line.startswith('CCLD_OBSERVER_PULL ')]
        uncaught={p.name:p.read_text().count('Traceback (most recent call last)') for p in d.glob('*.log') if 'Traceback (most recent call last)' in p.read_text()}
        byevents=collections.Counter((e['role'],e['state']) for e in events);cpu=sum(s['cpu_s']/s['wall_s'] for s in (data,clock))
        expected=WORLD*HZ*sec
        clock_faults=get(d/'clock-faults.json')
        checks={'duration':min(s['wall_s'] for s in (data,clock))>=sec-.05,'one_core':cpu<1,'board_intact':data['board']['wrong']==0 and data['board']['known']>sec*180 and stats['board_refresh']==stats['board_rpc'],'age':clock['max_age_s']<1.5,'clock_fault_exercised':clock_faults.get('short_clock_header',0)>0 and sum(clock['errors'].values())>=clock_faults['short_clock_header'],'healthy_children':not any(exits.values()) and not uncaught,'opened_512_ranks': data['raw_counts'].get('complete')==data['raw_counts'].get('entered')==expected,'all_fully_drained': data['closed']==sec and data['remaining']==0 and all(v==RECORDS_PER_NODE_OP*HZ*sec for v in data['cursors'].values()),'faults_recovered':stats['summary_short_header']>0 and byevents['summary','transport_recovered']>=stats['summary_short_header'] and byevents['summary','exhausted']==0,'dedicated_64_peer_samples':len(clock['by_host'])==64 and min(v['count'] for v in clock['by_host'].values())>=int(sec*1.85)}
        report=dict(virtual_nodes=NODES,virtual_ranks=WORLD,sample_window_s=sec,observer_cpu_cores=cpu,data_observer_cores=data['cpu_s']/data['wall_s'],clock_observer_cores=clock['cpu_s']/clock['wall_s'],max_sample_age_s=clock['max_age_s'],p99_peer_gap_s=clock['p99_age_s'],clock_samples=clock['samples'],clock_errors=clock['errors'],forced_clock_errors=clock_faults,board=data["board"],data_rpc=stats,data_loop_stalls=nstalls,retries={f'{k[0]}.{k[1]}':v for k,v in byevents.items()},gate=checks,formal_5min_pass=sec>=300 and all(checks.values()),raw_complete=expected,raw_counts=data['raw_counts'],unhandled=uncaught,summary_max_backlog=data['peak_queue'],fully_closed_steps=data['closed'],exits=exits)
        put(d/'report.json',report);print(json.dumps(report,indent=2))
        return all(checks.values())
    finally:
        if pause_task and not pause_task.done():
            pause_task.cancel()
            await asyncio.gather(pause_task, return_exceptions=True)
        for p in procs.values():
            if p.returncode is None:p.terminate()
        await asyncio.gather(*(p.wait() for p in procs.values()),return_exceptions=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--seconds',type=int,required=True)
    p.add_argument('--runtime',type=Path,required=True);a=p.parse_args()
    if not asyncio.run(main(a.directory.resolve(),a.seconds,a.runtime.resolve())): raise SystemExit(1)
