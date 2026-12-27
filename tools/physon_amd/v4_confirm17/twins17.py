"""Disjoint active inversion and pre-/post-perturbation pairs. Only data generation reads labels."""
import torch
import numpy as np
from pathlib import Path
import os
from gate32 import W,S,R,read,digest
from origin17 import C,Mesh3,Rig,solid,motion,strict
from train17 import make,filename
from volume13 import DATES,expand
from probe16 import PULSE,assay,expose
from rig13 import raster,ImageSet
from matter16 import Interior,frame_basis,lab
from inverse16 import decode
from families import targets,flexure
import families

DVR,SDV=[Path(os.environ[k]) for k in ("DVR","SDV")]
SEAL="e3c39c575fa8527e48e970d8a21b93937c6a523b6f60d9b4a12fb7474d6b462f"
SPACE=2026187300
PHASES=("fit","dev","cal","main","miss","stress","demo")


def parent():
    f=DVR/"records/lock.json"
    assert digest(f)==SEAL
    x=read(f)
    for k,v in x["programs"].items():
        assert digest(DVR/k)==v
    assert digest(DVR/"records/strategy.json")==x["strategy"]
    return x


def network(stage,seed,mode):
    source=SDV/"models"/filename(stage,seed,mode)
    assert digest(source)==parent()["weights"][source.name]
    model=make(stage,seed,mode)
    model.load_state_dict(C.pack(source),strict=True)
    return model.requires_grad_(False).eval()


def novel(points,a,b,rng):
    # A separate spectral ensemble. No fixed stress waveforms or held-out indices are used.
    coeff=rng.normal(size=(5,3))
    coeff/=np.linalg.norm(coeff,axis=1,keepdims=True)
    coeff*=rng.uniform(.45,2.65,size=(5,1))
    u=np.sin(points@coeff.T+rng.uniform(-np.pi,np.pi,size=5))
    f=.5+.47*np.tanh(u@rng.normal(size=5)*.90+.28*rng.normal())
    pole=rng.normal(size=3)
    pole/=np.linalg.norm(pole)
    axis=rng.normal(size=3)
    d=points@pole-rng.uniform(-.64,.64)+rng.uniform(.06,.40)*np.sin(points@axis+rng.uniform(-1.,1.))
    center=rng.uniform(-.75,.75,3)
    cut=(d[a]*d[b]<0.)
    region=np.linalg.norm(.5*(points[a]+points[b])-center,axis=1)<rng.uniform(1.12,2.45)
    gaps=(cut&region&(rng.random(len(a))>.06))|(rng.random(len(a))<.008)
    return f.astype(np.float32),gaps


def initial(m,group,start,n):
    old=families.NAMESPACE
    families.NAMESPACE=SPACE
    try:
        p,d=families.batch(m,16,group,start,n)
    finally:
        families.NAMESPACE=old
    # Half the fitting/development families are independently enriched.
    changing=group in ("fit","dev","cal") and (start//32)%2==1
    if changing:
        geom=Interior(m)
        xyz,a,b=[q.cpu().numpy() for q in (geom.xyz,geom.a,geom.b)]
        variants=[novel(xyz,a,b,np.random.default_rng([SPACE+4410,PHASES.index(group),start,j])) for j in range(2*n)]
        d["field"]=torch.as_tensor(np.stack([v[0] for v in variants]),device=m.device)
        d["gap"]=torch.as_tensor(np.stack([v[1] for v in variants]),device=m.device)
    assert all(torch.equal(x[::2],x[1::2]) for x in p.values())
    return p,d,changing


def impulse(m,public,group,start,n):
    ref=m.ref[:m.bound].cpu().numpy()
    out=[]
    for q in range(n):
        i=start+q
        rng=np.random.default_rng([SPACE+111,PHASES.index(group),i])
        layout=i%4 if group!="stress" else 4+i%2
        a=np.zeros((m.n,3),np.float32)
        if group!="miss":
            a[:m.bound]=flexure(ref,rng,layout,group=="stress")
        out.append(a)
    v=torch.tensor(np.stack(out),device=m.device).repeat_interleave(2,0)
    return lab(v,frame_basis(m,public["x"]))


@torch.no_grad()
def specimen(m,group,start,n=32,impact=True):
    public,d,enrich=initial(m,group,start,n)
    geom=Interior(m)
    frames,res=assay(geom,public,None,d["field"],d["gap"])
    record=dict(prior=public,acquisition=torch.stack(frames,1),field=d["field"],gap=d["gap"],
                layout=d["layout"][::2],probe_residual=res)
    if impact:
        kick=impulse(m,public,group,start,n)
        record["kick"]=kick
        for name in ("quiet","flex"):
            w=geom.chamber(public,None,d["field"],d["gap"])
            if name=="flex":
                w.advance(32)
                saved=w.frames[32]
                w.assimilate(torch.zeros_like(w.x),kick)
                w.frames[32]=saved
            y=w.finish()
            assert not y["violations"].any()
            record[name]=targets(y)
        assert torch.equal(record["quiet"]["x"][:,:9],record["flex"]["x"][:,:9])
        if group=="miss":
            assert not record["quiet"]["impulse"].any()
        else:
            assert (record["quiet"]["hit"]<=160).all()
    return record


def images(rig,d,group,start):
    index=PHASES.index(group)
    seed=3300000000+index*100000+start*13
    hard=group=="stress" or (group in ("fit","dev","cal") and (start//32)%2==1)
    probes=[]
    for j,t in enumerate(PULSE):
        f=expose(rig,d["acquisition"][:,j].contiguous(),t,seed+j,hard)
        if group=="miss":
            f=ImageSet(t,torch.zeros_like(f.rgb),torch.zeros_like(f.z))
        probes.append(f)
    shots={}
    for tag in ("quiet","flex"):
        if tag in d:
            shots[tag]=[raster(rig,d[tag]["x"][:,t//4],t,seed+4+j,group=="stress",2) for j,t in enumerate(DATES)]
    if shots:
        for i in range(3):
            assert torch.equal(shots["quiet"][i].rgb,shots["flex"][i].rgb)
            assert torch.equal(shots["quiet"][i].z,shots["flex"][i].z)
    return probes,shots
