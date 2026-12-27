"""Compute only on development sources before a speed policy or sensor gain is fixed."""
import time
from dataclasses import asdict
import numpy as np
import torch
import core32 as C
from gate32 import W,R,S,digest,read,success,persist
from inputs7 import PRIORS,FRAMES,load_core,data,check_priors
from observer7 import Observer,prior_view,measure
from engine7 import World,Policy,predict
from world4 import forecast,strict
from physics4 import prepare_mesh


def elapsed(fn):
    C.now()
    torch.cuda.reset_peak_memory_stats()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start=time.perf_counter()
    a.record()
    y=fn()
    b.record()
    wall=C.now()-start
    return y,dict(seconds=wall,gpu_ms=a.elapsed_time(b),peak=torch.cuda.max_memory_allocated()/2**20,
                  n=len(y["x"]),finite=y["finite"],residual=y["residual"].tolist(),
                  violations=y["violations"].tolist(),rate=len(y["x"])/wall)


def same(x,y):
    flags={k:torch.equal(x[k],y[k]) for k in ("x","v","first","cause","cum","violations","residual")}
    flags["packet"]=len(x["logs"])==len(y["logs"]) and all(a[0]==b[0] and all(torch.equal(i,j)
                         for i,j in zip(a[1:],b[1:])) for a,b in zip(x["logs"],y["logs"]))
    return dict(equal=all(flags.values()),fields=flags,dx=float((x["x"]-y["x"]).abs().max()),
                dv=float((x["v"]-y["v"]).abs().max()),events=int((x["first"]!=y["first"]).sum()))


def old_equal(y,z):
    return (torch.equal(y["x"],z["x"][:,::4]) and torch.equal(y["v"],z["v"][:,::4])
            and torch.equal(y["first"],z["first"]) and torch.equal(y["cum"],z["cum"][:,-1]))


def packets(m,d,links):
    return [measure(m,d,t,links) for t in FRAMES]


def accelerated():
    return read(R/"speed-r1/pilot7_101.json")["result"]["use_fast"]


@torch.no_grad()
def pilot(seed):
    strict()
    assert seed==101
    checks=check_priors()
    m=prepare_mesh(C.Mesh())
    t=C.now()
    d=data("dev")
    view=prior_view(d)
    pack=packets(m,d,True)
    prep=C.now()-t
    z=Observer().eval().requires_grad_(False).cuda()
    rows=[]
    for parent in PRIORS:
        base=load_core(parent,seed)
        fast=load_core(parent,seed,True)
        start=C.now()
        warm=[]
        for net in (base,fast):
            tmp=predict(m,net,z,view,pack[:1],"M",stop=37)
            del tmp
            warm.append(C.now()-start)
            start=C.now()
        for path in ("OPEN","M"):
            obs=[] if path=="OPEN" else pack
            if path=="OPEN":
                old=forecast(m,base,*view,128,limit=1.)
            y,s1=elapsed(lambda:predict(m,base,z,view,obs,path))
            if path=="OPEN":
                assert old_equal(y,old)
                del old
            a,s2=elapsed(lambda:predict(m,fast,z,view,obs,path))
            comp=same(y,a)
            print("PARITY",parent,path,comp,s1["seconds"],s2["seconds"],flush=True)
            rows.append(dict(parent=parent,path=path,standard=s1,fast=s2,match=comp,warm_s=warm))
            del a,y
    use=all(t["match"]["equal"] and t["fast"]["seconds"]<t["standard"]["seconds"] for t in rows)
    return dict(use_fast=use,unique=64,device=torch.cuda.get_device_name(),settings=asdict(Policy()),prior=True,
                models=checks,bench=rows,load_s=prep,work_units=64*8,status="PASS")
