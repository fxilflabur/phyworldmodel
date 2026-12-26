"""Privileged development-only hidden-field interventions. Never imported by the forecaster."""
import os
from pathlib import Path
import torch
import numpy as np
import core32 as C
from datax import schedule,parent
from run32 import configure


def alternative(peak,active,observed,crit,center,uniform,visible):
    left=torch.maximum(.75*center,peak/(.55 if visible else 1.)+2.e-7)
    right=1.25*center
    edit=(active&~observed if visible else active)&(left<right)
    out=torch.where(edit,left+uniform*(right-left),crit)
    # The original thresholds on anything already broken are immutable.
    assert torch.equal(out[~active],crit[~active])
    return out,edit


def compare_case(y,d,origin,changed,visible,exact=False):
    # All comparisons use original substeps, including the first and last available state.
    a,p=y["first"],d["first"]
    stop=256 if exact else origin
    a0=torch.where(a<=stop,a,257)
    p0=torch.where(p<=stop,p,257)
    assert torch.equal(a0,p0),"visible event history changed"
    for key in ("x","v"):
        assert torch.equal(y[key][:,:stop+1],d[key][:,:stop+1]),(key,stop,float((y[key][:,:stop+1]-d[key][:,:stop+1]).abs().max()))
    if visible or exact:
        end=min(128,stop)
        assert torch.equal(y["damage"][:,:end+1],d["damage"][:,:end+1])
    live=p>origin
    hit=(p<=256)&live
    other=(a<=256)&live
    vals={"edits":changed.sum(1),"live":live.sum(1),"hit":hit.sum(1),"other":other.sum(1),
          "xor":(hit^other).sum(1),"both":(hit&other).sum(1),"union":(hit|other).sum(1),
          "time_diff":((p!=a)&live).sum(1),"damage_diff":(y["damage"][:,origin]!=d["damage"][:,origin]).sum(1)}
    for key in ("x","v"):
        div=(y[key][:,origin+1:]-d[key][:,origin+1:]).norm(dim=-1).mean(-1)
        vals[key+"_end"]=div[:,-1]
        vals[key+"_window"]=div.mean(1)
        vals[key+"_16"]=div[:,63]
    assert not exact or (vals["xor"].sum()==0 and not vals["x_end"].any())
    return [{k:v for k,v in zip(vals,row)} for row in torch.stack([v.double() for v in vals.values()],1).cpu().tolist()]


def replay(m,d,stiff,crit):
    # Same operation order and continuous clock as P0. The only inputs from d
    # are the public control plan and initial notch. All positions are regenerated.
    dt=.03
    n,bonds=crit.shape
    x=m.ref.unsqueeze(0).repeat(n,1,1).clone()
    v=torch.zeros_like(x)
    first=torch.where(d["first"]==0,0,257).to(torch.int16)
    broken=first==0
    damage=broken.float()
    pos=x.new_empty(n,257,C.N,2)
    vel=torch.empty_like(pos)
    growth=x.new_empty(n,129,bonds,dtype=torch.float16)
    pos[:,0],vel[:,0],growth[:,0]=x,v,damage
    peak=x.new_zeros(n,bonds)
    marks={}
    rate=d["rate"][:,None,None]
    ramp=d["ramp"][:,None,None].clamp_min(1.e-4)
    time=0.
    for k in range(256):
        diff=x[:,m.d]-x[:,m.s]
        length=diff.norm(dim=2).clamp_min(1.e-6)
        st=(length-m.rest[None,:])/m.rest[None,:]
        mag=stiff*st*(~broken).float()
        force=m.scatter((mag/length)[:,:,None]*diff)
        time+=dt
        goal=m.ref.unsqueeze(0)+rate*torch.clamp(time/ramp,max=1.)*d["axis"]
        servo=4.*(goal-x)-.6*v
        v=(v+(force+servo)*dt)*(1.-.35*dt)
        x=x+v*dt
        inc=(st-crit*.55).clamp_min(0.)*(2.5*dt)
        damage=torch.where(broken,damage,(damage+inc).clamp(0.,1.))
        newly=(~broken)&((st>crit)|(damage>=1.))
        broken|=newly
        damage[newly]=1.
        first[newly]=k+1
        pos[:,k+1],vel[:,k+1]=x,v
        if k<128:
            peak=torch.maximum(peak,st)
            growth[:,k+1]=damage
            if k+1 in (76,128):
                marks[k+1]=(peak.clone(),damage>0)
    return dict(first=first,x=pos,v=vel,damage=growth,marks=marks)


@torch.no_grad()
def execute_twins(job):
    configure()
    assert 0<=job<4
    parent()
    px=Path(os.environ["PX"])
    sx=Path(os.environ["SX"])
    index=C.read_json(px/"records/panelx.json")
    assert index["role"]=="diagnostic-only" and index["first"]==1290000
    assert C.digest(px/"records/xplan.json")=="605e836be3eceadf547068016faade418c9d70ab92bf4f47d015bef0e314d26e"
    assert C.digest(px/"records/panelx.json")==C.read_json(px/"records/xplan.json")["panel"]
    m=C.Mesh()
    params=schedule()
    start=C.now()
    rows=[]
    timing=[]
    for i in range(job*64,job*64+64,16):
        f=sx/f"data/dev_{i:04d}.pt"
        g=sx/f"oracle/material_dev_{i:04d}.pt"
        assert all(C.digest(z)==index["files"][z.name] for z in (f,g))
        load=C.now()
        d=C.load_part(f)
        material=C.load_part(g)
        k,c=material["k"],material["crit"]
        center=.095*torch.as_tensor(params["crit_scales"][i:i+16],device=m.device)[:,None]
        ready=C.now()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        base=replay(m,d,k,c)
        compare_case(base,d,128,torch.zeros_like(c,dtype=torch.bool),True,True)
        marks=base["marks"]
        del base
        for origin in (76,128):
            peak,observed=marks[origin]
            u=torch.rand(c.shape,device=m.device,generator=torch.Generator(device=m.device).manual_seed(2026123000+i+1000*origin))
            for visible in (True,False):
                alt,edits=alternative(peak,d["first"]>origin,observed,c,center,u,visible)
                v=replay(m,d,k,alt)
                measured=compare_case(v,d,origin,edits,visible)
                for j,row in enumerate(measured):
                    rows.append(dict(family=i+j,origin=origin//4,visible=int(visible),**row))
                del v
        b.record()
        te=C.now()
        timing.append(dict(offset=i,load_s=ready-load,elapsed_s=te-ready,cuda_ms=a.elapsed_time(b),
                           unique=16,controls=16,alternatives=64))
    return dict(work_units=64*5,tag="dev_twins",families=64,exact=True,panel=C.digest(px/"records/panelx.json"),
                prefix_checks=64*4,rows=rows,timing=timing,elapsed_s=C.now()-start)
