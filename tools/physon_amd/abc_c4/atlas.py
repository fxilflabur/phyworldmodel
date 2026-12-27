"""Prior dictionary under *public* geometry. No import of reference solver or specimen generator.
The inexpensive surrogate uses only peak-dependent softening, never the private law or accumulated q.
"""
import numpy as np
import torch
from grip import Rig,geometries,STEPS,COMMANDS
from trial import S,RECORD,LINE,digest,read,now,profile

COUNT=1024


def proposals(device):
    # A single fixed prior shared by all geometries. No source index or fitted material.
    g=np.random.default_rng(48310788)
    local=g.uniform(-1.,1.,(COUNT,4))
    family=g.integers(0,3,size=COUNT)
    local[family==1,1]=local[family==1,0]
    local[family==1,3]=local[family==1,2]
    local[family==2,2:]=local[family==2,:2]
    delta=.76*local+.24*g.uniform(-1.,1.,(COUNT,1))
    mod=1.+.42*delta
    limit=1.+.15*delta+.13*g.uniform(-1,1,(COUNT,4))
    points=torch.as_tensor(np.stack([mod,limit],2),device=device,dtype=torch.float32)
    return points


def library_path(i):
    return S/"stats"/f"prior_{i:02}.pt"


@torch.no_grad()
def propagate(m,shape,materials):
    width,gap,notch,side=shape
    assert width==m.width
    count=len(materials)*len(COMMANDS)
    lo=torch.arange(len(materials),device=m.device).repeat_interleave(len(COMMANDS))
    action=torch.arange(len(COMMANDS),device=m.device).repeat(len(materials))
    k0=4.*materials[lo,:,0][:,m.ez]
    threshold=.08*materials[lo,:,1][:,m.ez]
    present=(side*m.mids[:,0]<=(width-1)/2-notch)|((m.mids[:,1]-gap).abs()>=.10)
    free=present.expand(count,-1)
    x=m.ref.expand(count,-1,-1)
    v=torch.zeros_like(x)
    maxstrain=torch.zeros_like(k0)
    shape=m.shapes[action]
    ramp=m.ramps(STEPS)[action]
    dt=10.24/STEPS
    curve=[];reaction=0.
    for j in range(STEPS):
        st,unit=m.geometry(x)
        maxstrain=torch.maximum(st,maxstrain)
        soft=(.05*(maxstrain/.05).square()).clamp_max(.19)
        inner=m.scatter((st*k0*(1.-soft)*free)[...,None]*unit)
        reaction=reaction-(inner[:,:,1]@m.tz)
        if (j+1)%(STEPS//2)==0:
            curve.append(reaction*(2./STEPS));reaction=0.
        vn=(v+dt*inner)*(1.-.32*dt)
        edge=m.ref+ramp[:,j+1,None,None]*shape
        v=torch.where(m.anchors,(edge-x)/dt,vn)
        x=torch.where(m.anchors,edge,x+dt*v)
        free=free&(st<=threshold*(1.-.92*soft))
    curve.extend([(present[None]&~free).float()@m.eb,(x-m.ref)[:,:,1].abs()@m.sz])
    return torch.stack(curve,-1).view(len(materials),len(COMMANDS),4,4)


@torch.no_grad()
def benchmark(seed):
    stats=[];best={}
    for w in (8,12):
        m=Rig(w);points=proposals(m.device);shape=(w,1,3,-1)
        ref=propagate(m,shape,points[:128])
        for n in (128,256,512,1024):
            def batch(i):
                spec=(w,(1,-1,0,-2,2)[i],(3,2,4,3,5)[i],(-1,1,-1,1,1)[i])
                return propagate(m,spec,points[:n])
            r=profile(batch,n,n,1,4)
            check=batch(0)
            err=float((check[:128]-ref).abs().max())
            assert err<1.e-5 and torch.isfinite(check).all(),err
            stats.append(dict(**r,width=w,delta=err))
            print(stats[-1],flush=True)
        best[str(w)]=max((r for r in stats if r["width"]==w),key=lambda r:r["rate"])["batch"]
    return dict(trials=stats,batch=best,profiles=COUNT,work_units=sum(t["valid_cases"] for t in stats)*len(COMMANDS))


@torch.no_grad()
def build(i):
    assert LINE=="c"
    t=now()
    shape=geometries()[i]
    m=Rig(shape[0])
    bs=read(RECORD/"c-assets/speed_101.json")["result"]["batch"][str(shape[0])]
    points=proposals(m.device)
    out=torch.cat([propagate(m,shape,sub) for sub in points.split(bs)])
    assert torch.isfinite(out).all()
    sim=now()-t
    f=library_path(i)
    with f.open("xb") as h:torch.save(dict(geo=shape,response=out.half().cpu()),h)
    return dict(index=i,file=f.name,shape=shape,sha=digest(f),batch=bs,simulation_s=sim,total_s=now()-t,
                work_units=len(out)*len(COMMANDS))


def hashes():
    from analysis_shared import details
    if LINE=="c":
        table={x["file"]:x["sha"] for x in details(RECORD,"c-atlas")}
    else:table=read(RECORD/"receipt.json")["atlas"]
    assert len(table)==len(geometries())
    return table


def load_atlas(expected=None):
    rows=[]
    for i,shape in enumerate(geometries()):
        f=library_path(i)
        if expected is not None:assert digest(f)==expected[f.name],f
        z=torch.load(f,weights_only=True,map_location="cpu")
        assert tuple(z["geo"])==shape
        rows.append(z["response"])
    return torch.stack(rows).cuda().float()
