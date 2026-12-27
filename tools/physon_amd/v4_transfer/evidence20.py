"""Auxiliary training on previously unused probe families; no collision labels."""
import torch
from torch.nn import functional as F
from consistency20 import Evidence,evidence_tokens,token_geometry
from parents20 import solid
from grid19 import Brick,observe
from families20 import SHAPES,family,geometry,probe_images,design
from interior19 import estimate,LIMIT
from gate32 import R,read,digest


def build_cache(part,index,g,j,seed):
    from learn20 import load
    opt=read(R/"optics.json")
    # Separate block offsets, not the volumes used by the dynamic head.
    j+=128
    code,quality=design("V",g,j)
    m,rig,_=geometry(code)
    d=family(m,"V",g,j)
    p=d["prior"]
    net=solid(seed)
    x=observe(m,rig,p,net,probe_images(rig,d,"V",g,j),True)
    z=estimate(m,load("B",seed),x,p,opt["prior"],opt["decode"])
    a,b=evidence_tokens(m,p,net,x,z)
    extra=LIMIT[2]-len(m.edges)
    values=dict(sequence=F.pad(a,(0,0,0,0,0,extra)),context=F.pad(b,(0,0,0,extra)),
                gap=F.pad(d["gap"],(0,extra)),live=F.pad(~z["absent"],(0,extra)),
                mask=(torch.arange(LIMIT[2],device=m.device)<len(m.edges)).expand(len(x),-1),
                kind=torch.full((len(x),),code,device=m.device,dtype=torch.long))
    return values,dict(geometry=code,quality=quality,block=j,assays=192,nominal=96,source=g,
                       sensor=digest(R/"optics.json"),probe=float(d["probe_residual"].max()),
                       energy=float(a[...,0:3].abs().mean()),brier=float((z["prob"]-d["gap"].float()).square().mean()))


def objective(d):
    geos=[]
    masks=[]
    for shape in SHAPES[:4]:
        m=Brick(shape,False,"cuda")
        g,mask=token_geometry(m)
        extra=LIMIT[2]-len(m.edges)
        geos.append(F.pad(g,(0,0,0,extra)))
        mask=F.pad(mask,(0,extra),value=-1.e4)
        masks.append(F.pad(mask,(0,0,0,extra)))
    table,mask=torch.stack(geos),torch.stack(masks)
    def loss(net,idx):
        ix=d["kind"][idx]
        odds=net(d["sequence"][idx],d["context"][idx],table[ix],mask[ix])
        use=d["mask"][idx].float()
        w=use*(1.+d["live"][idx].float())
        bce=F.binary_cross_entropy_with_logits(odds,d["gap"][idx].float(),reduction="none")
        return ((w*bce).sum(1)/w.sum(1).clamp_min(1.)).mean()
    return loss
