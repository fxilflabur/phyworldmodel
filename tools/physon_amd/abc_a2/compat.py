"""Confirm deployable models in the exact input regime before independent testing."""
import torch
from trial import LINE,prior,STEPS,now,read,RECORD,W,S,digest,SEEDS,inherited
import mechanics as M
from learn2 import model,load_net,ARMS
from fast import accelerate, fingerprints
import commands
from parent import EXPECTED

BASELINES=("ft2","a1")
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
    if arm=="a1":
        assert inherited()==EXPECTED
        net=model(base,5)
        p=W.parents[1]/"inherited"/f"act_{seed}.pt"
        net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True)["state"],strict=True)
        return net.eval().requires_grad_(False)
    assert arm=="ft2"
    return base


def control(m,obs,arm,at,limit):
    return dict(access={"ft2":"base","a1":"act"}.get(arm,arm))


@torch.no_grad()
def test(seed):
    m=M.mesh()
    base,limits=prior(m,seed)
    files=collection([seed])
    timing=[];res=[]
    for at in STEPS:
        obs,u,c,p,t,r=M.make(m,"dev",0,64,at)
        h=commands.compose(m,c,p,at,False,True,at==76,"dev")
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
                front=M.rollout(m,c,h,M.observe(m,net,obs,u,at),net,limits[at],stop=h["onset"],**kw)
                nxt=M.rollout(m,c,h,front["state"],net,limits[at],stop=128-h["onset"],**kw)
                assert torch.equal(nxt["x"],y["x"][:,h["onset"]:])
                M.equal(nxt,y,("first","haz","damage"))
                hold=commands.compose(m,c,p,at,False,False,at==76,"dev")
                other=M.rollout(m,c,hold,M.observe(m,net,obs,u,at),net,limits[at],stop=h["onset"],**kw)
                M.equal(front,other,("x","v","first","haz","damage"))
                assert torch.equal(front["state"]["time"],other["state"]["time"])
            stat=M.metrics(y,ref,obs["first"])
            row=dict(at=at,arm=arm,exact=True,plain=a,fast=b,vel=float(stat["vel"].mean()),
                     pos=float(stat["pos"].mean()),mae_kinetic=float(stat["ke"].mean()))
            timing.append(row)
            res.extend([float(y["residual"].max()),float(w["residual"].max())])
            print(row,flush=True)
    return dict(arms=timing,exact=True,restart=True,physics=max(res),violations=0,
                work_units=64*(2*len(ARMS2)+3)*2,accelerator=fingerprints())
