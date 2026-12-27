"""Separated inference interface. Zero material IDs, no future measurements or labels."""
from pathlib import Path
import torch
import numpy as np
from student import ARMS, Learner, PUBLIC, subset
from trial import W,S,RECORD,digest,read,SEEDS,inherited

FIXED=("variation",)
PRIMARY=("norm","raw","blind","swap")
POWERS=(.45,.65,.85,1.,1.25,1.5)
GRID={f"v{i}{j}":(a,b) for i,a in enumerate((.5,.85,1.2)) for j,b in enumerate(POWERS)}


def check_models():
    assert not inherited()
    files={}
    for seed in SEEDS:
        phase="c-fitdev" if seed<=102 else "c-fit"
        result=read(RECORD/phase/f"fit_{seed}.json")["result"]
        assert result["work_units"]==32*3072*len(ARMS)
        for p,h in result["weights"].items():
            assert digest(S/"models"/p)==h
            files[p]=h
    assert len(files)==24
    return files


def old_curve(q,pair):
    # Published cubic prior. Does not call the new generator.
    knots=torch.arange(9,device=q.device).float()*.02
    x=q[...,None]+knots.pow(3)/(3*.05**2)
    k=4.*(1.-2.*pair[0]*x).clamp_min(.5)
    c=.08*(1.-3.*pair[1]*x).clamp_min(.5)
    return torch.stack((k,c),-1)


def strict_view(view):
    assert set(view)==PUBLIC
    assert all(t.isfinite().all() for t in view.values())
    assert (view["r"][:,-2:]==0).all()


def estimate(m,view,arm,seed,models,scale):
    strict_view(view)
    r=view["r"].clamp_min(0.)
    if arm in FIXED:
        q=torch.diff(r,dim=1,prepend=torch.zeros_like(r[:,:1])).clamp_min(0.).sum(1)*r.amax(1).square()/(3*.05**2)
        return {"table":old_curve(q,scale)}
    assert arm in ARMS or arm=="swap"
    method="norm" if arm=="swap" else arm
    if arm=="swap":
        # Rotate by a full source. The same history id is retained but from a different plate.
        view=dict(view,force=view["force"].roll(6,0))
    net=Learner().cuda()
    p=S/"models"/f"{method}_{seed}.pt"
    assert digest(p)==models[p.name]
    net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True)["state"])
    net.eval()
    out=[net(m,subset(view,ids),method)["table"] for ids in torch.arange(len(r),device=m.device).split(384)]
    y=torch.cat(out)
    assert torch.isfinite(y).all() and (y>0.).all() and (torch.diff(y,dim=2)<=1.e-6).all()
    return {"table":y}
