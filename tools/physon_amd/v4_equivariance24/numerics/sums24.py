"""Order-independent two-part reduction of the inference-time FP32 material axis only."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch

QUANTUM=1<<47
ENABLED=ContextVar("ft24_material_reduction",default=False)


def stable_sum(value,axis):
    # Maximum is shared by the same physical terms in any order. For FP32 terms its exponent is
    # within [-148,128] including subnormals. Both that scale and its square fit in FP64.
    if value.dtype!=torch.float32 or not 1<=value.size(axis)<=32:
        raise ValueError("Expected at most 32 FP32 summands on a material axis")
    peak=value.abs().amax(axis,keepdim=True)
    _,exp=torch.frexp(peak)
    scale=torch.ldexp(torch.ones_like(peak,dtype=torch.float64),47-exp)
    u=value.double()*scale
    high=u.round()
    low=((u-high)*QUANTUM).round()
    # For <=32 summands, |sum(high)| <= 2**52 and |sum(low)| <= 2**51.
    # All intermediate integer sums fit exactly, regardless of the reduction tree.
    v=high.sum(axis)+low.sum(axis)/QUANTUM
    return (v/scale.squeeze(axis)).float()


def install():
    import network24,update24
    if getattr(network24.reduce_terms,"two_part",False):
        assert update24.reduce_terms is network24.reduce_terms
        return
    original=network24.reduce_terms
    assert update24.reduce_terms is original
    def routed(value,axis,exact):
        if not (exact and ENABLED.get()):
            return original(value,axis,exact)
        return stable_sum(value,axis)
    routed.two_part=True
    # Use a context-local switch so the sealed control stays available, including nested calls.
    network24.reduce_terms=update24.reduce_terms=routed


@contextmanager
def two_part(enabled=True):
    install()
    token=ENABLED.set(bool(enabled))
    try:
        yield
    finally:
        ENABLED.reset(token)
