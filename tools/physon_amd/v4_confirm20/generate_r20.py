"""Independent populations and supervised feature caches."""
import numpy as np
import torch
from import20 import R,S,C,models,previous_lock,strict,timed,SPACE
from gate32 import digest,read
from families20 import geometry,design,seedkey,generate,unseen,intervene,probe_images,frames,family,SHAPES
from families import targets
from grid19 import probe,observe
from fork17 import unique
from monitor18 import predicted
from matter16 import specimen
from interior19 import estimate
from consistency20 import supplemental
from refine19 import features,pad

TRAIN=dict(A=72,B=144)
DEV=dict(A=4,B=8)


def exposure(m,g,j,n=32):
    if g not in ("fit","dev","cal"):
        return family(m,"A",g,j,n)
    d=generate(m,"A",g,j,n)
    p=d["prior"]
    d["acquisition"],d["probe_residual"]=probe(m,p,truth=d)
    t,kicks=unseen(m,p,g,j)
    rng=np.random.default_rng([SPACE,j,seedkey("A",g,j),776])
    # Emphasize the final available observation while randomizing actual onset inside the gap.
    late=rng.integers(76 if g!="cal" else 84,96,n)
    if g!="cal":
        late[::4]=rng.integers(6,76,len(late[::4]))
    replacement=torch.as_tensor(late,device=m.device).repeat_interleave(2)
    t[:,0]=replacement
    d["shock"]=t
    for case in ("still","kick"):
        w=m.world(p,None,d["field"],d["gap"])
        if case=="kick":
            for clock in sorted(set(late.tolist())):
                w.advance(clock)
                dv=kicks[:,0]*(t[:,:1]==clock)[...,None]
                intervene(w,clock,dv)
        d[case]=targets(w.finish())
    return d


def spectral(points,rng):
    # A random 3D Fourier mixture and sparse inclusions; no held-out functional law.
    c=rng.integers(3,10)
    waves=rng.normal(size=(c,3))
    waves=waves/np.linalg.norm(waves,axis=1,keepdims=True)
    waves*=rng.uniform(1.3,4.2,(c,1))
    mix=np.sin(points@waves.T+rng.uniform(-3.,3.,c))@rng.normal(size=c)/np.sqrt(c*.55)
    mix+=rng.uniform(-.5,.5)+rng.normal(0.,.16,len(points))
    return (.5+.46*np.tanh(mix*rng.uniform(1.1,2.35))).astype(np.float32)


def inversion(m,g,j,n=32):
    if g not in ("fit","dev","cal"):
        return family(m,"B",g,j,n)
    d=generate(m,"B",g,j,n)
    code,condition=design("B",g,j)
    hard=(j//4)%4 in (2,3)
    if hard:
        q=m.xyz.cpu().numpy()
        samples=[spectral(q,np.random.default_rng([seedkey("B",g,j),127,i])) for i in range(2*n)]
        d["field"]=torch.as_tensor(np.stack(samples),device=m.device)
    d["acquisition"],d["probe_residual"]=probe(m,d["prior"],truth=d)
    return d


def latent(a,m,rig,d,photos,opt):
    p=d["prior"]
    x=observe(m,rig,p,a["net"],photos,True)
    z=estimate(m,a["field"],x,p,opt["prior"],opt["decode"])
    z["uncertain"]=supplemental(m,p,a["net"],x,z,a["evidence"])
    return x,z


def make(part,g,j,seed):
    a=models(part,seed)
    opt=previous_lock()["policy"]
    code,kind=design(part,g,j)
    m,rig,_=geometry(code)
    d=exposure(m,g,j) if part=="A" else inversion(m,g,j)
    p=d["prior"]
    optics=probe_images(rig,d,part,g,j)
    if part=="A":
        _,est=unique(a,p,optics,a["pre"])
        views=frames(rig,d,g,j)
        previous,tape=predicted(a["geom"],a["rig"],a["net"],p,est,views)
        records=[]
        for name in ("still","kick"):
            diffs=[]
            for key in ("x","v"):
                dx=d[name][key][:,24,:150]-previous[key][:,24,:150]
                delta=specimen(dx-dx.mean(1,keepdim=True),m.axes(p))
                diffs.append(delta)
            records.append(torch.cat(diffs,2))
        event=torch.arange(128,device=m.device).ge(64).float()
        arrays=dict(signal=torch.cat((tape["still"],tape["kick"])),event=event,target=torch.cat(records))
    else:
        x,z=latent(a,m,rig,d,optics,opt)
        sequence,query=features(m,p,a["net"],x,z)
        arrays=dict(sequence=sequence,query=query,field=d["field"],kind=torch.full((64,),code,device=m.device,dtype=torch.long))
    return arrays,dict(source=g,kind=kind,part=part,seed=seed,geometry=code,probe=float(d["probe_residual"].max()))


@torch.no_grad()
def cache(part,index):
    assert 0<=index<DEV[part]+TRAIN[part] and not (R/"lock.json").exists()
    strict()
    group="dev" if index<DEV[part] else "fit"
    j=index if group=="dev" else index-DEV[part]
    seed=101+((j//4+3*(j%4))%8)
    t=C.now()
    (data,info),cost=timed(lambda:make(part,group,j,seed),64)
    assert all(v.isfinite().all() for v in data.values())
    f=S/f"work/y{part}_{index}.pt"
    C.store(f,{k:v.cpu().contiguous() for k,v in data.items()})
    return dict(index=index,j=j,source=group,part=part,info=info,cost=cost,name=f.name,sha=digest(f),
                wall=C.now()-t,work_units=64)


def record(part,i):
    return read(R/("init" if i==0 else "cache")/f"data{part}_{i}.json")["result"]


def dataset(part,dev=False):
    data=[]
    for i in range(DEV[part]) if dev else range(DEV[part],DEV[part]+TRAIN[part]):
        z=record(part,i)
        f=S/"work"/z["name"]
        assert z["source"]==("dev" if dev else "fit") and digest(f)==z["sha"]
        d=C.pack(f)
        data.append(d if part=="A" else pad(d))
    return {k:torch.cat([q[k] for q in data]).cuda() for k in data[0]}
