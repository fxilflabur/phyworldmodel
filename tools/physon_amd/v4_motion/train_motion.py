"""Matched unfreezing and on-policy four-substep updates from measured motion only."""
import gc
import os
from pathlib import Path
import numpy as np
import torch
import core32 as C
from gate32 import W,S,R,read,digest,success
from load4 import data,exact
from physics4 import inputs,prepare_mesh
from world4 import forecast,strict
from transformer4 import FullTransformer
from train_sensor import adapt_inputs,restore_old,loss_for
from sensor import observed_prefix
from window_data import trace,window,FRAMES,ONCE,ANSWER,INDEXED
from window_train import objective,precision,Step,benchmark,make

SEEDS=tuple(range(101,109))
F5,K5=map(Path,(os.environ["F5"],os.environ["K5"]))
PRIOR="374d141d16e53a928160d8c7a4907d5b36ca289b73934ef350f4f8ae388b8a23"
BS=16


def previous(seed):
    assert seed in SEEDS and digest(F5/"records/lock.json")==PRIOR
    f=K5/f"models/fill_{seed}.pt"
    assert digest(f)==read(F5/"records/lock.json")["weights"][f.name]
    return f


def load(f):
    net=FullTransformer("C")
    net.load_state_dict(C.pack(f),strict=True)
    return net.eval().requires_grad_(False).cuda()


def one_path(seed,key):
    if key=="fill":
        path=previous(seed)
    else:
        assert key in ("all","fill_ste","all_ste")
        arm={"all":"fitAll","fill_ste":"freeFill","all_ste":"freeAll"}[key]
        phase="adapt" if key=="all" else "train"
        path=S/f"models/{key}_{seed}.pt"
        assert digest(path)==read(R/f"{phase}/{arm}_{seed}.json")["result"]["model"]["weights"]
    return load(path),digest(path)


@torch.no_grad()
def safety(m,net):
    strict()
    d=data("dev",0,16)
    ref=inputs(d,128)
    measured=observed_prefix(ref,"none")
    bad=(dict(ref[0],damage=torch.full_like(ref[0]["damage"],float("nan"))),ref[1])
    check=observed_prefix(bad,"none")
    assert torch.equal(check[0]["damage"],measured[0]["damage"])
    out=forecast(m,net,*measured,128,limit=1.)
    recs,once,_=trace(m,net,check,128)
    for rec,f in zip(recs,FRAMES[128]):
        j=f*4-128
        assert torch.equal(rec["x"],out["x"][:,j]) and torch.equal(rec["v"],out["v"][:,j])
        assert torch.equal(rec["live"],out["first"]>f*4)
        state={k:rec[k] for k in INDEXED}
        state.update(once)
        x,v,live,raw=window(m,net,state,"STE")
        assert torch.equal(rec["raw"],raw)
        assert torch.equal(x,out["x"][:,j+4]) and torch.equal(v,out["v"][:,j+4])
        assert torch.equal(live,out["first"]>f*4+4)
    return dict(hidden=True,replay=True,frames=FRAMES[128],examples=16)


@torch.no_grad()
def episodes(m,net,split,batches):
    strict()
    full={}
    times=[]
    for i in range(batches):
        t=C.now()
        d=data(split,i*64)
        view=observed_prefix(inputs(d,128),"none")
        loaded=C.now()
        rows,static,_=trace(m,net,view,128)
        end=C.now()
        for row,f in zip(rows,FRAMES[128]):
            row.update(goal_x=d["x"][:,4*f+4],goal_v=d["v"][:,4*f+4])
        span=slice(64*i,64*i+64)
        for key in (*ONCE,*INDEXED,*ANSWER):
            sample=static[key] if key in ONCE else rows[0][key]
            if key not in full:
                shape=(64*batches,)+(() if key in ONCE else (4,))+sample.shape[1:]
                dtype=torch.float16 if key in ("material","initial","history","raw") else sample.dtype
                full[key]=torch.empty(shape,device=m.device,dtype=dtype)
            if key in ONCE:
                full[key][span].copy_(static[key])
            else:
                for j,r in enumerate(rows):
                    full[key][span,j].copy_(r[key])
        times.append(dict(load_s=loaded-t,roll_s=end-loaded,pack_s=C.now()-end))
        del d,view,rows,static,sample,r,row
    return full,dict(windows=64*batches*4,times=times,bytes=sum(v.numel()*v.element_size() for v in full.values()))


def pilot(seed):
    m=prepare_mesh(C.Mesh())
    old=restore_old(seed)
    source,_=one_path(seed,"fill")
    guard=safety(m,source)
    tr,_=adapt_inputs("fit",64)
    windows,_=episodes(m,source,"fit",1)
    precision()
    g=torch.Generator(device=m.device).manual_seed(8321)
    out={}
    units=0
    for k,net,n,lr,loss in (("all",old,512,.0005,loss_for(m,tr,False)),
                             ("ste",source,256,.0001,objective(m,windows,"STE"))):
        jobs=[(ix,) for ix in torch.randperm(n,generator=g,device=m.device).split(BS)]
        test=make(net)
        assert sum(p.numel() for p in test.parameters() if p.requires_grad)==43060
        loss(test,jobs[0][0]).backward()
        norm={key:sum(float(p.grad.abs().sum()) for p in module.parameters()) for key,module in test.named_children()}
        assert all(np.isfinite(x) and x>0 for x in norm.values())
        del test
        trial=benchmark(lambda:make(net),loss,jobs,lr,warm=4,reps=n//16-4)
        out[k]=dict(grad=norm,trial=trial)
        units+=2*(n-64)
        print("PROFILE",k,trial["selected"],trial["speedup"],flush=True)
    return dict(status="PASS",guard=guard,work_units=units,methods=out)
