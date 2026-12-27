"""Confirm deployable models in the exact input regime before independent testing."""
import torch
from trial import LINE,prior,STEPS,now,read,RECORD,W,S,digest,SEEDS,inherited
import mechanics as M
from learn2 import model,load_net,ARMS
from fast import accelerate, fingerprints
from previous import policy,recover

BASELINES=("ft2","b1")
ARMS2=BASELINES+ARMS


def collection(seeds):
    files={}
    for s in seeds:
        phase=LINE+"-fitdev" if s<=102 else LINE+"-fit"
        q=read(RECORD/phase/f"fit_{s}.json")["result"]
        assert q["work_units"]==2048*4*3
        for name,h in q["weights"].items():
            assert digest(S/"models"/name)==h
            files[name]=h
    assert len(files)==len(seeds)*3
    return files


def network(base,seed,arm,files):
    if arm in ARMS:return load_net(base,arm,seed,files)
    if arm=="b1":return base
    assert arm=="ft2"
    return base


def control(m,obs,arm,at,limit):
    if arm=="b1":
        label="support" if at==76 else "fast"
        return dict(correct=policy(label,recover(m,obs,at),limit))
    return {}


@torch.no_grad()
def test(seed):
    m=M.mesh()
    base,limits=prior(m,seed)
    files=collection([seed])
    timing=[];res=[]
    for at in STEPS:
        obs,u,c,p,t,r=M.make(m,"dev",0,64,at)
        h=M.drive(m,c,p,at)
        ref=M.advance_ref(m,c,r,t,128,h)
        for arm in ARMS2:
            net=network(base,seed,arm,files)
            kw=control(m,obs,arm,at,limits[at])
            def full(net2,check=()):
                return M.rollout(m,c,h,M.observe(m,net2,obs,u,at),net2,limits[at],checkpoint=check,**kw)
            fast=accelerate(net)
            before=now()
            y=full(net);a=now()-before
            before=now()
            w=full(fast,(20,47,81))
            b=now()-before
            M.equal(y,w,("x","v","first","haz","damage"))
            if arm=="joint":
                oracle=M.rollout(m,c,h,dict(M.observe(m,net,obs,u,at),v=r["v"]),net,limits[at],
                                 schedule=ref["first"],oracle_k=t["k"])
                M.equal(oracle,ref)
                same=M.rollout(m,c,h,M.observe(m,net,obs,u,at),net,limits[at],schedule=y["first"])
                M.equal(same,y,("x","v","first"))
            stat=M.metrics(y,ref,obs["first"])
            row=dict(at=at,arm=arm,exact=True,plain=a,fast=b,vel=float(stat["vel"].mean()),
                     pos=float(stat["pos"].mean()),mae_kinetic=float(stat["ke"].mean()))
            timing.append(row)
            res.extend([float(y["residual"].max()),float(w["residual"].max())])
            print(row,flush=True)
    return dict(arms=timing,exact=True,restart=True,physics=max(res),violations=0,
                work_units=64*(2*len(ARMS2)+2)*2,accelerator=fingerprints())
