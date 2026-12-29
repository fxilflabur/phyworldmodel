"""Reference-only data generator for staggered, zero-, one- and two-event camera streams."""
import torch
import numpy as np
from common import solid,estimate
from scenes import key,prepare,oracle,image_seed,SPLIT
from generators import flexure
from matter16 import lab,specimen
from volume13 import DATES
from memory22 import jump
from rig13 import ImageSet, raster
from local15 import LocalBasis
from monitor18 import features,configuration

VARIANTS=("none","first","both","second")


def repeats(items,n):
    return {k:v.repeat_interleave(n,0) for k,v in items.items()}


def impact(m,p,identity,start,panel):
    """All four paired variants use identical measurement noise and exterior parameters."""
    shocks=[]
    clocks=[]
    n=len(p["x"])//2
    ref=m.ref[:m.bound].cpu().numpy()
    for i in range(start,start+n):
        gen=np.random.default_rng([*identity,i,71])
        t1=int(gen.integers(5,32))
        t2=int(gen.integers(49,79))
        if SPLIT[identity[1]]=="fit2":  # Broaden the training schedule independently of the test.
            t1=int(gen.integers(3,42))
            t2=int(gen.integers(t1+26,91))
        if panel=="late":
            t2=int(gen.integers(81,96))
        if panel=="occluded":
            t2=int(gen.integers(48,65))
        modes=[]
        for _ in range(2):
            style=gen.integers(4) if panel!="ood" else gen.integers(4,6)
            delta=np.zeros((m.n,3),np.float32)
            delta[:m.bound]=flexure(ref,gen,style,False)
            modes.append(delta)
        clocks.append([t1,t2])
        shocks.append(np.stack(modes))
    clocks=torch.as_tensor(clocks,device=m.device).repeat_interleave(2,0)
    moves=lab(torch.as_tensor(np.stack(shocks),device=m.device).repeat_interleave(2,0),m.axes(p))
    has=torch.tensor([[0,0],[1,0],[1,1],[0,1]],device=m.device,dtype=torch.bool)
    times=torch.where(has[None],clocks[:,None,:],200).flatten(0,1)
    return times,moves.repeat_interleave(4,0)


def reference(m,p,d,identity,start,panel):
    times,moves=impact(m,p,identity,start,panel)
    pr=repeats(p,4)
    w=m.world(pr,None,d["field"].repeat_interleave(4,0),d["gap"].repeat_interleave(4,0))
    for t in sorted(set(times[times<96].cpu().flatten().tolist())):
        w.advance(t)
        before=w.frames.get(t)
        dv=(moves*(times==t)[...,None,None]).sum(1)
        jump(w,dv)
        if before is not None:
            w.frames[t]=before
    y=w.finish()
    valid=(torch.arange(41,device=m.device)[None]*4<=times.min(1).values[:,None])
    quiet=y["x"][::4].repeat_interleave(4,0)
    assert torch.equal(quiet[valid],y["x"][valid])
    return times,y


def cameras(rig,y,identity,start,panel):
    packets=[]
    b=len(y["x"])
    rng=np.random.default_rng([*identity,start,505])
    phase=rng.integers(0,3,size=b//8)
    for j,t in enumerate(DATES):
        im=raster(rig,y["x"][:,t//4],t,image_seed(identity,start,254+j),panel in ("noise","ood"),8)
        # Each sensor has its own schedule. Each received pixel is from the current time only.
        camera=(phase[:,None]+j)%3
        mask=np.arange(3)[None]!=camera
        if panel=="occluded":
            mask=np.arange(3)[None]==camera
            if j in (4,5):
                mask[:]=False
        if panel=="blank":
            mask[:]=False
        valid=torch.as_tensor(mask,device=rig.device).repeat_interleave(8,0)[:,:,None,None]
        rgb=im.rgb.masked_fill(~valid[...,None],0)
        z=im.z.masked_fill(~valid,0)
        if panel=="glitch" and j==2:
            # A transient 2-pixel lateral calibration slip on all visible channels.
            rgb=torch.roll(rgb,2,3)
            z=torch.roll(z,2,3)
            rgb[:,:,:,:2]=0
            z[:,:,:,:2]=0
        packets.append(ImageSet(t,rgb,z))
    return packets


def recorded(app,split,panel,start,n):
    identity=key(split,"events",panel)
    m,rig,_,p,d,survey=prepare(app,split,"events",panel,start,n)
    times,y=reference(m,p,d,identity,start,panel)
    return m,rig,p,survey,times,y,cameras(rig,y,identity,start,panel)


def innovations(app,m,rig,p,survey,images):
    _,est=estimate(app,m,rig,p,survey)
    pr,post=repeats(p,4),repeats(est,4)
    local=LocalBasis(rig,pr)
    nominal=m.world(pr,solid(app),post["material"],post["absent"])
    sig=[]
    mat=configuration(m,pr,post)
    prev=0
    for im,t in zip(images,DATES,strict=True):
        assert im.step==t
        nominal.advance(t)
        sig.append(features(local.inspect(nominal,im,prev,mat)))
        prev=t
    return pr,post,nominal.finish(),torch.stack(sig,1)


def labels(m,pr,nominal,signal,times,truth):
    dates=times.new_tensor(DATES)
    prior=times.new_tensor((0,)+DATES[:-1])
    seen=((times[:,None]>=prior[None,:,None])&(times[:,None]<dates[None,:,None])).any(2)
    recent=seen|torch.cat([torch.zeros_like(seen[:,:1]),seen[:,:-1]],1)
    count=(times[:,None]<dates[None,:,None]).sum(2)
    y=torch.stack((seen,recent,count>0,count>1),2).float()
    dst=[]
    for k in ("x","v"):
        err=(truth[k]-nominal[k])[:,dates//4,:m.bound]
        dst.append(specimen(err-err.mean(2,keepdim=True),m.axes(pr)))
    return dict(signal=signal.half(),labels=y,target=torch.cat(dst,-1).half(),times=times)
