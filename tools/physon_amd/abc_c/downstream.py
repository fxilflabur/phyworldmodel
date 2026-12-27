import torch
import numpy as np

import plate as p
from trial import profile,checkout,now


def scalar():
    from fractions import Fraction as Q
    rows=[]
    for steps in (1,5,20,100):
        for cycles in (1,6):
            for fatigue in (False,True):
                r0=Q(1,20)
                q=Q(0)
                for _ in range(cycles):
                    for i in range(steps):
                        q+=((r0*(i+1)/steps)**3-(r0*i/steps)**3)/(3*r0**2)
                assert q==Q(cycles,60)
                cap=Q(2,25)*max(Q(1,2),1-3*q*fatigue)
                assert cap>r0 and (cap<Q(3,50))==(fatigue and cycles==6)
                after=Q(2,25)*max(Q(1,2),1-3*(q+Q(3,50)**3/(3*r0**2))*fatigue)
                assert (after<Q(3,50))==(fatigue and cycles==6)
                rows.append(dict(steps=steps,cycles=cycles,fatigue=fatigue,limit=float(cap),final_probe_break=bool(after<Q(3,50))))
    return rows


@torch.no_grad()
def bench(seed):
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    m=p.Plate()
    v,t=p.expand(m,p.source(m,"dev",0,32))
    def run(n):return p.probe(m,v,t,n)
    a,b,c=run(128),run(256),run(512)
    def summary(x):
        hit=x["hit"].view(32,4,6)
        active=hit[:,2:,1:4]
        return dict(ordered=int((active[:,:,0]>active[:,:,2]).sum()),
                    reverse=int((active[:,:,0]<active[:,:,2]).sum()),
                    ties=int((active[:,:,0]==active[:,:,2]).sum()),
                    hold_equal=bool((hit[:,:,0]==hit[:,:,1]).all()),
                    elastic_equal=bool((hit[:,0,1]==hit[:,0,3]).all()),res=x["residual"].tolist())
    def check(x,y):
        u=x["hit"].clamp_max(x["force"].shape[1])/x["force"].shape[1]
        w=y["hit"].clamp_max(y["force"].shape[1])/y["force"].shape[1]
        return dict(mean_delta=float((u-w).abs().mean()),p95=float(torch.quantile((u-w).abs(),.95)),
                    pos=float((x["x"]-y["x"]).norm(dim=-1).mean()),
                    change=float(((x["hit"]>x["force"].shape[1])!=(y["hit"]>y["force"].shape[1])).float().mean()))
    dev=dict(low=summary(a),medium=summary(b),high=summary(c),coarse=check(a,b),fine=check(b,c))
    print(dev,flush=True)
    trials=[]
    for n in (8,16,32,64):
        inputs=[p.expand(m,p.source(m,"bench",64*i,n)) for i in range(4)]
        result=profile(lambda i:p.probe(m,*inputs[i]),n*24,n*24,1,3)
        result["sources_per_batch"]=n
        trials.append(result)
        print("baseline",result,flush=True)
    return dict(reference=dev,trials=trials,single_bond=scalar(),margin=float(t["margin"].min()),
                source=checkout(),work_units=32*24*3+4*24*(8+16+32+64),steps=[128,256,512])


def execute(arm,seed,graph):
    if arm=="bench":return bench(seed)
    if arm in ("fit","speed"):
        from learn import fit,pilot
        return (fit if arm=="fit" else pilot)(seed)
    if arm in ("cal","confirm","dry"):
        from scoring import run
        return run(seed,cal=arm=="cal",precheck=arm=="dry")
    raise ValueError(arm)
