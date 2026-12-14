"""Framework-side delay in one training process. No test flag is sent to the analyzer."""
import os,sys,runpy,time,json
from pathlib import Path
assert not os.environ.get("NCCL_CCLD_FAULT_KIND")
if int(os.environ['RANK'])==14:
    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup
    from megatron.core import parallel_state as ps
    import torch
    import torch.distributed as dist
    original=_ParamAndGradBucketGroup.start_grad_sync
    seen=[]
    def start(self,*args,**kwargs):
        seen.append(time.monotonic_ns())
        if len(seen)==10:
            dp=dist.get_process_group_ranks(ps.get_data_parallel_group(with_context_parallel=True))
            assert dp==[14,30,46,62] and ps.is_pipeline_last_stage() and len(self.buckets)==1
            torch.cuda.synchronize()
            t=time.monotonic_ns()
            time.sleep(3.5)
            u=time.monotonic_ns()
            print('FRAMEWORK_LATE',json.dumps(dict(rank=14,group=dp,ordinal=len(seen),begin=t,end=u)),flush=True)
        return original(self,*args,**kwargs)
    _ParamAndGradBucketGroup.start_grad_sync=start
runpy.run_path(str(Path(__file__).resolve().with_name('gpt70.py')),run_name='__main__')
if int(os.environ['RANK'])==14:
    print("FRAMEWORK_CALLS",len(seen),flush=True)
