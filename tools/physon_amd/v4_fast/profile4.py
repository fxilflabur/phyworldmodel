"""Measure actual B64 trajectories and probe the exact reduction order of the installed stack."""
import torch
import numpy as np
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from paired4 import load_net
from physics4 import prepare_mesh,inputs
from world4 import strict,forecast
from load4 import timed,data
import core32 as C


def patterns():
    x=torch.randn((64,3072,4,8),device="cuda")
    y=x.sum(-1)
    result={}
    def check(k,z):
        result[k]=int((z!=y).sum())
    check("linear",sum(x.unbind(-1)))
    import itertools
    for order in itertools.permutations((0,1,2)):
        r=list(x.unbind(-1))
        for k in order:
            r=[(v+r[j|(1<<k)]) if j&(1<<k)==0 else v for j,v in enumerate(r)]
        check("".join(map(str,order)),r[0])
    wide=torch.randn((8,1600,20,4,8),device="cuda")
    truth=wide.sum(2)
    extra={}
    for n in (1,2,4,5,8,10,16):
        parts=[sum(wide[:,:,j::n].unbind(2)) for j in range(n)]
        extra[str(n)]=int((truth!=sum(parts)).sum())
    return dict(dot=result,neighbors=extra,tl_div=hasattr(tl,"div_rn"),ld_div=hasattr(libdevice,"div_rn"))


@torch.no_grad()
def profile(seed):
    strict()
    m=prepare_mesh(C.Mesh())
    net=load_net(seed)
    d=data("dev")
    args=(m,net,*inputs(d,128),128)
    warm=forecast(*args,limit=1.6,stop=144)
    del warm
    baseline,report=timed(lambda:forecast(*args,limit=1.6))
    taps={}
    handles=[]
    for key,module in net.named_modules():
        if key not in ("node_time","bond_time","now","cells","particles","bonds","bonds.embed","bonds.context",
                       "bonds.qkv","bonds.post","bonds.norm","bonds.read","particles.post","particles.qkv"):
            continue
        def begin(mod,args,k=key):
            pair=[torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)]
            taps.setdefault(k,[]).append(pair)
            pair[0].record()
        def end(mod,args,out,k=key):
            taps[k][-1][1].record()
        handles.append(module.register_forward_pre_hook(begin))
        handles.append(module.register_forward_hook(end))
    y,measured=timed(lambda:forecast(*args,limit=1.6))
    for h in handles:
        h.remove()
    assert all(torch.equal(y[k],baseline[k]) for k in ("x","v","first","cum"))
    total={}
    for k,events in taps.items():
        samples=[a.elapsed_time(b) for a,b in events]
        total[k]=dict(n=len(samples),ms=sum(samples),p50=np.median(samples),p95=np.quantile(samples,.95))
    test=patterns()
    print("PROBE",test,flush=True)
    print("SEGMENTS",[(k,round(q["ms"],2)) for k,q in total.items()],flush=True)
    return dict(role="dev",baseline=report,instrumented=measured,layers=total,parity=True,work_units=128,
                reductions=test,triton=triton.__version__,seed=seed)
