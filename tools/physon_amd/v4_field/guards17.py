"""Pre-confirmation causal and physics interventions, development families only."""
import numpy as np
import torch
from gate32 import R,read,digest
from origin17 import C,strict,packets,prior_view
from outcome17 import (system,options,warmup,inputs,paths,means,make15,make16,sheet,
                       call15,call17,infer,assay)
from local15 import PerNode
from volume13 import Chamber,DATES
from rig13 import ImageSet
from matter16 import Interior
from probe16 import Reader
from inverse16 import decode
from metrics17 import aligned,rank_quality
from revision8 import advance
from observer13 import predict


def blank(v):
    return ImageSet(v.step,torch.zeros_like(v.rgb),torch.zeros_like(v.z))


def probe15(a,d,images,opt):
    rig,m,net=a["rig"],a["m"],a["net"]
    policy=opt["15"]["local"]
    public=d["prior"]
    local=PerNode(rig,Chamber(m,public,net),public,a["body"],a["local"],public["category"].float(),"local",policy)
    body=PerNode(rig,Chamber(m,public,net),public,a["body"],None,public["category"].float(),"body")
    for frame in images[:4]:
        local.frame(frame)
        body.frame(frame)
    try:
        local.frame(images[3])
        raise AssertionError("repeat accepted")
    except ValueError:
        pass
    correction=local.changes[-1][1]
    assert correction[:,:150].norm(dim=-1).mean()>1.e-4 and correction[:,:150].mean(1).abs().max()<2.e-6
    local.w.advance(45)
    body.w.advance(45)
    changed=(local.w.lastforce-body.w.lastforce).norm(dim=-1)
    assert (changed.amax(1)>0).all()
    y=call15(a,d,images,"local",opt)
    late=call15(a,d,images[:6]+[blank(z) for z in images[6:]],"local",opt)
    assert torch.equal(y["x"][:,:20],late["x"][:,:20]) and not torch.equal(y["x"][:,-1],late["x"][:,-1])
    empty=call15(a,d,[blank(z) for z in images],"local",opt)
    original=Chamber(m,public,net).finish()
    assert torch.equal(empty["x"],original["x"]) and torch.equal(empty["first"],original["first"])
    ref=d["truth"]["x"][:,:,:150]
    _,rotation,_=aligned(ref*ref.new_tensor([-1.,1.,-1.]),ref)
    _,distance,_=aligned(ref*ref.new_tensor([-1.,1.,1.]),ref)
    assert rotation.mean()<1.e-8 and distance.mean()>.05
    return dict(duplicate=True,causal=True,unmeasured=True,proper_rotation=True,rotation=float(rotation.mean()),reflection=float(distance.mean()),
          max_force_gap=float(changed.max()),motion=float(correction.abs().mean()),steps=4*160+90)


def probe16(a,d,images,opt):
    rig,g=a["rig"],a["geom"]
    public=d["prior"]
    real=images[0]
    x,est=infer(a,public,real,opt)
    duplicate=public.copy()
    duplicate["material"]=d["material"]
    try:
        Reader(g,rig,duplicate,a["net"])
        raise AssertionError("Leak accepted")
    except ValueError:
        pass
    same=[ImageSet(p.step,p.rgb.reshape(32,2,3,*p.rgb.shape[1:])[:,:1].expand(-1,2,-1,-1,-1,-1,-1).reshape_as(p.rgb),
                p.z.reshape(32,2,3,*p.z.shape[1:])[:,:1].expand(-1,2,-1,-1,-1,-1).reshape_as(p.z)) for p in real]
    x_same,tied=infer(a,public,same,opt)
    torch.testing.assert_close(x_same[::2],x_same[1::2],atol=3.e-6,rtol=0.)
    for k in ("material","prob"):
        torch.testing.assert_close(tied[k][::2],tied[k][1::2],atol=.0002,rtol=.0001)
    nobody,default=infer(a,public,[blank(p) for p in real],opt)
    assert not nobody.any()
    assert torch.equal(default["material"],a["prior"]["mean"].expand(64,-1))
    assert torch.equal(default["prob"],a["prior"]["missing"].expand(64,-1))
    assert (est["material"][::2]-est["material"][1::2]).abs().mean()>.01
    # Collision images or reference trajectories cannot update the frozen inversion.
    q=decode(a["inverse"],x,a["prior"],opt["16"])
    assert torch.equal(q["material"],est["material"]) and torch.equal(q["prob"],est["prob"])
    return dict(twins=True,masked=True,blank_prior=True,frozen=True,assays=3*192,source_gap=float((x[::2]-x[1::2]).abs().mean()))


def probe17(a,d,opt):
    m,base,entry,nets=a
    view=prior_view(d)
    seq=packets(m,d,True)
    y=call17(a,view,seq,"LATCH",opt)
    old=advance(m,base,entry,view,seq,(1.,.24),True)
    assert all(torch.equal(y[k],old[k]) for k in ("x","v","first","work","cause","violations"))
    assert y["post_force"].size(1)==64
    # Material placement controls see identical data; a masked neighbor is never a legal message.
    torch.manual_seed(97133)
    history=torch.randn(2,96,4,20,device="cuda")
    sensor=torch.randn(2,96,4,12,device="cuda")
    neighbor=torch.randn(2,96,6,14,device="cuda")
    mask=torch.rand(2,96,6,device="cuda")>.25
    invalid=neighbor.clone()
    invalid[~mask]+=11.
    altered=neighbor.clone()
    altered[...,7:]+=2.
    deltas={}
    for arm in ("self","blind","bias","kv"):
        fn=lambda x:nets[arm](history,sensor,x,mask)
        prior=fn(neighbor)
        assert torch.equal(prior,fn(invalid))
        delta=float((prior-fn(altered)).abs().max())
        assert (delta==0.)==(arm in ("self","blind"))
        deltas[arm]=delta
    return dict(held=True,mask=True,crossed=deltas,full_window=True,steps=256)


@torch.no_grad()
def guard(stage,seed):
    assert not (R/"lock.json").exists() and seed in (101,102)
    strict()
    model=system(stage,seed,False)
    opt=options()
    if stage==15:
        d=make15(model["m"],"dev",0,64)
    elif stage==16:
        d=make16(model["m"],"dev",0,32)
        z,energy=assay(model["geom"],d["prior"],None,d["material"],d["gap"])
        d["acquisition"]=torch.stack(z,1)
    else:
        d=sheet("dev")
    images,h=inputs(stage,d,model["rig"] if stage!=17 else None,"dev",0)
    warmup(stage,model,d,images,opt)
    guard={15:lambda:probe15(model,d,images,opt),16:lambda:probe16(model,d,images,opt),
           17:lambda:probe17(model,d,opt)}[stage]()
    trial=paths(stage,model,d,images,opt,seed,0)
    scores={k:means(v,trial["names"]) for k,v in trial["values"].items()}
    return dict(status="PASS",source="dev",seed=seed,stage=stage,price=digest(R/"price.json"),
                inspection=guard,scores=scores,times=trial["logs"],feedback=trial["feedback"],
                work_units=len(scores)*64)
