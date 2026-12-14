"""Describe a supported Megatron schedule once, without per-step hooks or test labels."""
import os
if os.getenv('CCLD_HANDOFF_NATIVE_LINKS')=='1':
    from ccld.analyzer.dense_runtime import submission as _passive
    import json,socket,sys,torch
    def _layout(module,args):
        if type(module).__name__!='DistributedDataParallel' or not hasattr(module,'bucket_groups'):return
        _registration.remove()
        try:
            from megatron.core import parallel_state as ps
            import torch.distributed as dist
            decoder=module.module
            if type(decoder).__name__!='GPTModel' or ps.get_virtual_pipeline_model_parallel_world_size() is not None:return
            groups=lambda gp:dist.get_process_group_ranks(gp)
            dp=groups(ps.get_data_parallel_group(with_context_parallel=True))
            pp=groups(ps.get_pipeline_model_parallel_group())
            buckets=[int(t.grad_data.numel())for group in module.bucket_groups for t in group.buckets]
            tied=bool(decoder.share_embeddings_and_output_weights)
            count=int(decoder.shared_embedding_or_output_weight().numel()) if tied and dist.get_rank() in (pp[0],pp[-1]) else 0
            if not buckets:return
            x=dict(g=dist.get_rank(),tp=groups(ps.get_tensor_model_parallel_group()),dp=dp,pp=pp,first=buckets[0],nb=len(buckets),tie=count)
            with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
                sock.settimeout(.1)
                sock.connect(os.environ['NCCL_CCLD_NODE_SOCKET']+'.graph')
                sock.sendall((json.dumps(x)+'\n').encode())
        except Exception as exc:
            print('metadata_unavailable',type(exc).__name__,file=sys.stderr,flush=True)
    _registration=torch.nn.modules.module.register_module_forward_pre_hook(_layout)
