"""Opt-in Megatron coalesced-DP launch. TP producers use native stream evidence."""
import os
if os.environ.get('CCLD_HANDOFF_NATIVE_LINKS')=='1':
    import torch.distributed as dist
    from ccld.tools.transparent_handoff import install
    native=dist.distributed_c10d
    names=('all_reduce','broadcast','reduce','all_gather','all_gather_into_tensor','_all_gather_base','reduce_scatter','reduce_scatter_tensor','_reduce_scatter_base','all_to_all_single')
    old=[(obj,name,getattr(obj,name))for obj in (native,dist) for name in names if hasattr(obj,name)]
    install()
    for obj,name,f in old:setattr(obj,name,f)
    from . import pulse
    pulse.start()
