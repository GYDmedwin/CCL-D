"""Opt-in Megatron sequence-parallel semantic markers for eager training.

Run under each worker, e.g. torchrun ... --module ccld.tools.megatron_sp train.py ...
Only known Megatron call sites may set the tag. Missing native support leaves
ordinary RCCL telemetry unchanged. This module does not patch torch.distributed.
"""
import ctypes
from functools import wraps
import inspect
import os
import runpy
import sys
import warnings

_installed = None


def _wrap_alias(alias, mod, mp, exchange, kind, dist):
    # Check callable identity, not function names in user code. Wrapping
    # only these aliases excludes plain TP and the SP-equivalent geometry.
    import weakref
    verified = weakref.WeakKeyDictionary()

    def code(f):
        return getattr(inspect.unwrap(f), '__code__', None) if f is not None else None

    mapping = getattr(mod, '_GatherFromSequenceParallelRegion', None)
    if mapping:
        scatter = getattr(mod, '_ReduceScatterToSequenceParallelRegion', None)
        owners = (getattr(mapping, 'forward' if kind == 1 else 'backward', None),
                  getattr(scatter, 'backward' if kind == 1 else 'forward', None))
        bridge = code(getattr(mod, '_gather_along_first_dim' if kind == 1 else
                              '_reduce_scatter_along_first_dim', None))
    else:
        linear = getattr(mod, 'LinearWithGradAccumulationAndAsyncCommunication', None)
        owners = (getattr(linear, 'forward', None) if kind == 1 else None,
                  getattr(linear, 'backward', None))
        bridge = None
    sites = {code(f) for f in owners if code(f) is not None}

    @wraps(alias)
    def wrapped(*args, **kwargs):
        group = kwargs.get('group')
        supported = False
        if group is not None and sites:
            try:
                # Read only the directly enclosing call sites. No frame,
                # tensor, work handle or execution graph escapes this call.
                caller = sys._getframe(1).f_code
                supported = ((bridge is not None and caller is bridge and sys._getframe(2).f_code in sites)
                             if mapping else caller in sites)
            except (ValueError, AttributeError):
                pass
        marker = 0
        if supported:
            try:
                tp = mp.get_tensor_model_parallel_group()
                if group is tp:
                    member = True
                elif tp is not None:
                    prev = verified.get(group)
                    member = prev is not None and prev() is tp
                    if not member:
                        member = dist.get_process_group_ranks(group) == dist.get_process_group_ranks(tp)
                        if member:
                            verified[group] = weakref.ref(tp)
                else:
                    member = False
                if member:
                    n, r = group.size(), group.rank()
                    if 0 <= r < n < 2**31 and n > 1:
                        marker = (kind << 62) | (n << 31) | r
            except (RuntimeError, AssertionError, TypeError, KeyError, ValueError, AttributeError):
                pass
        if not marker:
            return alias(*args, **kwargs)
        prior = exchange(marker)
        try:
            return alias(*args, **kwargs)
        finally:
            exchange(prior)
    return wrapped


def install():
    global _installed
    if _installed is not None:
        return _installed
    try:
        exchange = ctypes.CDLL(None).ccldSequenceScopeV1
    except AttributeError:
        warnings.warn('CCL-D SP markers unavailable. Check the preloaded RCCL version.', RuntimeWarning)
        return 0
    exchange.argtypes = (ctypes.c_uint64,)
    exchange.restype = ctypes.c_uint64
    import torch.distributed as dist
    from megatron.core import parallel_state as mp
    from megatron.core.tensor_parallel import layers, mappings
    hooks = 0
    for mod in (layers, mappings):
        for kind, name in enumerate(('dist_all_gather_func', 'dist_reduce_scatter_func'), 1):
            alias = getattr(mod, name, None)
            if callable(alias):
                setattr(mod, name, _wrap_alias(alias, mod, mp, exchange, kind, dist))
                hooks += 1
    if hooks != 4:
        warnings.warn('CCL-D found only %d/4 Megatron aliases. Unobserved calls retain normal labels.' % hooks)
    _installed = hooks
    return hooks


def main():
    if len(sys.argv) < 2:
        raise SystemExit('usage: python -m ccld.tools.megatron_sp train.py [arguments...]')
    script = os.path.abspath(sys.argv[1])
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(script))
    install()
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
