"""Safety, signal-path and full-trajectory tests restricted to development/calibration sources."""
import math
import torch
import numpy as np
import core32 as C
from gate32 import W,S,R,read,digest
from world4 import forecast,strict,initial_history
from load4 import restore,inputs,data,timed,exact
from physics4 import prepare_mesh,plan,frame_inputs,material_sequence,current,static_inputs,initial_peak
from transformer4 import FullTransformer,CUTS,decode
from measurex import scene,truth
from aggregatex import combine


def subview(v,n,start=0):
    return tuple({k:t[start:start+n] for k,t in b.items()} for b in v)


def parity(a,b):
    return dict(same=exact(a,b),delta=float((a["x"]-b["x"]).abs().max()),
                masks=int(((a["first"]<=256)!=(b["first"]<=256)).sum()),
                times=int((a["first"]!=b["first"]).sum()))


def audit(m,net,d,at=76):
    view=inputs(d,at)
    opts=dict(at=at,limit=.55,stop=at+8)
    y=forecast(m,net,*view,**opts,debug=True)
    altered={k:v.clone() for k,v in d.items()}
    altered["x"][:,at+1:]=float("nan")
    altered["first"][altered["first"]>at]=at+1
    altered["damage"][:,at+1:]=float("nan")
    altered["v"].zero_()
    new=inputs(altered,at)
    assert all(torch.equal(g[k],b[k]) for g,b in zip(view,new) for k in g)
    assert exact(y,forecast(m,net,*new,**opts))
    # The two ledgers intentionally disagree but cannot affect motion in record mode.
    x=forecast(m,net,*view,at,limit=1.e-12,stop=at+4,commit=False)
    h=forecast(m,net,*view,at,limit=1000.,stop=at+4,commit=False)
    disagreements=int((x["first"]!=h["first"]).sum())
    assert disagreements>0 and torch.equal(x["x"],h["x"]) and torch.equal(x["v"],h["v"])
    hit=forecast(m,net,*view,at,limit=1.e-12,stop=at+4,debug=True)
    assert torch.equal(hit["x"][:,1],x["x"][:,1]) and torch.equal(hit["v"][:,1],x["v"][:,1])
    assert not hit["debug"][1]["live"].any() and not hit["debug"][1]["pair"].any()
    gap=float((hit["v"][:,2]-x["v"][:,2]).abs().max())
    assert gap>0
    del h,x,hit
    # Isolate time history and spatial context while holding all numerical inputs fixed.
    change={}
    for name in ("current","no_node_time","no_bond_time","isolated","no_region","no_neighbors"):
        q=forecast(m,net,*view,**opts,access=CUTS[name],debug=True)
        a=y["debug"][0]
        b=q["debug"][0]
        delta={k:float((a[k]-b[k]).abs().max()) for k in ("k","force","risk")}
        delta["velocity"]=float((q["v"][:,1]-y["v"][:,1]).abs().max())
        assert min(delta[k] for k in ("k","force","velocity"))>0,name
        change[name]=delta
    return dict(origin=at//4,ledger_disagreements=disagreements,first_step_equal=True,zero_after_cut=True,
                v_gap=gap,blocked_future=True,signals=change)


@torch.no_grad()
def check(seed):
    strict()
    m=prepare_mesh(C.Mesh())
    d=data("dev")
    models={}
    for law in ("H","C"):
        net,access,_=restore(law,seed)
        cases={k:v[:2] for k,v in d.items()}
        models[law]=[audit(m,net,cases,at) for at in (76,128)]
    v=inputs(d,76)
    # Compare B16 and B64 on the very same 64 samples.
    warm=forecast(m,net,*subview(v,16),76,limit=.55,stop=84)
    del warm
    times=[]
    parts=[]
    for k in range(0,64,16):
        y,perf=timed(lambda:forecast(m,net,*subview(v,16,k),76,limit=.55,stop=108))
        times.append(perf)
        parts.append(y)
    joined={k:torch.cat([val[k] for val in parts]) for k in ("x","v","cum","first")}
    del y,parts
    group,run=timed(lambda:forecast(m,net,*v,76,limit=.55,stop=108))
    test=parity(joined,group)
    del group,joined
    torch.cuda.empty_cache()
    ref,full=timed(lambda:forecast(m,net,*v,76,limit=.55))
    repeat,again=timed(lambda:forecast(m,net,*v,76,limit=.55))
    assert exact(ref,repeat)
    sample=scene(m,ref,d,1.,76)
    assert np.isfinite(sample).all()
    print("VALID",models["C"][0]["signals"],test,full,flush=True)
    return dict(status="PASS",source="dev",models=models,paired_test=test,steps=32,
                profile16=times,profile64=run,reference=full,repeated=again,exact=True,work_units=64*4)


def assess(code,seed,graph):
    from decide4 import screen
    return screen(code,seed,graph)
