"""Fitting only. Supervise future occupancy on a separately acquired 3-D family."""
import torch
from torch.nn import functional as F
from mechanics20 import Hazard,run_volume
from gate32 import R,read,digest
from families20 import family,geometry,design,probe_images
from grid19 import observe
from interior19 import estimate
from actions19 import mount,action
from parents20 import solid


def training_volume(part,index,g,j,seed):
    from learn20 import load
    opt=read(R/"optics.json")
    code,_=design("V",g,j)
    model=load("B",seed)
    net=solid(seed)
    m,rig,cut=geometry(code)
    d=family(m,"V",g,j)
    frames=probe_images(rig,d,"V",g,j)
    p=d["prior"]
    x=observe(m,rig,p,net,frames,True)
    est=estimate(m,model,x,p,opt["prior"],opt["decode"])
    # No genuine surface cut or held-out length is used to train fracture corrections.
    key="strike"
    truth=action(m,p,dict(material=d["field"],absent=d["gap"]),None,key)
    stream=torch.Generator(device=m.device).manual_seed(3100020+index)
    pred=run_volume(m,p,est,net,key,sample=stream,record=False)
    rows=pred["samples"]
    assert len(rows)==20
    for i,row in enumerate(rows):
        a=truth["first"].gather(1,row.pop("ix"))
        row["target"]=torch.stack((a<=i*8,a<=i*8+4,a<=i*8+8,a==0),2).float()
    arrays={k:torch.cat([v[k] for v in rows]) for k in rows[0]}
    info=dict(n=64,geometry=code,source=g,inputs=len(rows)*64,assays=192,nominal=96,action=key,
              sensor=digest(R/"optics.json"),probe=float(d["probe_residual"].max()),
              truth_breaks=int(((truth["first"]<=160)&(truth["first"]>0)).sum()),
              predicted=int(((pred["first"]<=160)&(pred["first"]>0)).sum()),
              mse=float((est["material"]-d["field"]).square().mean()))
    return arrays,info


def volume_loss(d):
    def risk(net,ix):
        z=net(d["history"][ix].float(),d["near"][ix].float(),d["mask"][ix])
        loss=F.binary_cross_entropy_with_logits(z,d["target"][ix],reduction="none")
        usable=d["live"][ix].float()
        return ((loss[...,0]+.6*loss[...,1]+.80*loss[...,2]+.25*loss[...,3])*usable).sum()/usable.sum().clamp_min(1.)
    return risk
