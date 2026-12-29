"""Disjoint display examples. Every distinct material relabeling is inferred again from the pixels."""
import torch
import numpy as np
from itertools import permutations
from pathlib import Path
from catalog import init,augment
from env24 import ROOT,SEEDS,save,write,sha,numpy


def store_input(dest,m,p,frames,active):
    z=dict(shape=np.array(m.shape),active=active[:1])
    z.update({key:v[:1] for key,v in p.items()})
    for v in frames:
        z[str(v.step)+"_rgb"]=v.rgb[:3]
        z[str(v.step)+"_depth"]=v.z[:3]
    save(dest,**z)


@torch.no_grad()
def visual(mode):
    app,nets,cfg=init(101)
    from contract24 import expanded,expanded_images
    from compare24 import posterior,binary,existing
    from world24 import relabel,move_mass,simulate
    from families24 import acquire
    from checkpoint24 import encode
    pth=ROOT/"products"/"samples"
    pth.mkdir(parents=True,exist_ok=True)
    m,rig,p,images,truth,_,err=acquire(app,"demo",mode,2624,1)
    n,k=p["materials"].shape[:2]
    store_input(pth/(("blank" if mode=="none" else mode)+".npz"),m,p,images,
                torch.ones(n,k,dtype=torch.bool,device=m.device))
    if mode=="trio":
        alias,mask,permutation=augment(m,p,[624,1024])
        store_input(pth/"aliases.npz",m,alias,images,mask)
    if mode in ("none","five"):
        return dict(mode=mode,inputs=1)
    choices=torch.tensor(list(permutations(range(k))),device=m.device)
    r=len(choices)
    perm=choices.repeat(n,1)
    q=relabel(expanded(p,r),perm)
    frames=expanded_images(images,r)
    estimates,raw=posterior(app,m,rig,q,frames,nets,cfg,False,True)
    if k==2:
        signal=existing(app,m,rig,q,frames,False)
        estimates["sorted"]=binary(app,m,q,signal,True)
        estimates["raw"]=binary(app,m,q,signal,False)
    # Independent physical reference; display only, never passed to the predictor.
    reference=simulate(m,p,None,truth)
    table=dict(orders=choices,table=p["materials"][0],ref=m.ref,core=m.core,internal=m.mask,bound=np.array(m.bound),
        a=m.a,b=m.b,shell=p["shell"][0],ref_x=reference["x"],ref_first=reference["first"],
        ref_prob=truth["prob"],edges=m.edges)
    for name,z in estimates.items():
        y=simulate(m,q,app.physics,z,cutpoint=name=="refined")
        aligned=move_mass(z["prob"],perm.argsort(1))
        table[name+"_prob"]=aligned.reshape(n,r,*aligned.shape[1:])
        table[name+"_x"]=y["x"].view(n,r,*y["x"].shape[1:])
        table[name+"_first"]=y["first"].view(n,r,-1)
        table[name+"_gap"]=z["gaps"].view(n,r,-1)
        if name in ("set","refined"):
            for key in ("prob","first","x","gap"):
                values=table[name+"_"+key]
                assert torch.equal(values,values[:,:1].expand_as(values)),(name,key,float((values-values[:,:1]).abs().max()))
        if name=="refined":
            record=encode(app,m,q,z,y["state"])
            save(pth/f"checkpoint_{mode}.npz",**record)
    # Keep the full single-device coordinates for inspection separate from browser quantization.
    f=pth/f"tracks_{mode}.npz"
    save(f,**table)
    return dict(mode=mode,r=r,n=n,file=f.name,hash=sha(f),summary=[mode,n,r,list(estimates)])
