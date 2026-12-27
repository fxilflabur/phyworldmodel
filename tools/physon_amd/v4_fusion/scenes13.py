"""Disjoint reproducible simulation families. The sampler is never imported by the observer."""
import numpy as np
import torch
from bodies10 import Mesh3,rotation
from volume13 import masks,hypotheses,reference,STEPS

GROUPS=("fit","dev","cal","main","miss","stress","example")
SEED=2026143000
SPLIT13=(512,64,64,256,64,128,64)
SPLIT14=(256,32,32,256,64,128,16)


def scene(m,stage,group,start,count):
    i=GROUPS.index(group)
    assert 0<=start<start+count<=(SPLIT13 if stage==13 else SPLIT14)[i]
    assert stage in (13,14)
    ref=m.ref.cpu().numpy()
    interior=masks(m)[0].cpu().numpy()
    target=ref[:m.bound]
    rows=[]
    stress,miss=group=="stress",group=="miss"
    for j in range(start,start+count):
        gen=np.random.default_rng([SEED,stage,i,j])
        # No category, gap or propagation state is encoded in mass.
        mass=np.full(m.n,1.18,np.float32)
        materials=np.array([[gen.uniform(.04,.25),gen.uniform(.66,.96)],
                            [gen.uniform(.72,.96),gen.uniform(.22,.50)]],np.float32)
        shape=j%4 if not stress else 4+j%2
        if shape<3:
            kind=target[:,shape]>gen.uniform(-.7,.7)
        elif shape==3:
            kind=np.max(abs(target),axis=1)<1.7
        elif shape==4:
            kind=(target[:,0]+.6*target[:,1]-.65*target[:,2])>gen.uniform(-.7,.7)
        else:
            kind=np.linalg.norm(target,axis=1)<gen.uniform(1.45,2.25)
        if gen.random()<.5:
            kind=~kind
        cat=np.r_[kind.astype("int64"),np.full(m.n-m.bound,gen.integers(0,2),dtype="int64")]
        x=ref.copy()
        if stage==13:
            gap=gen.uniform(1.30,1.65)
            speed=gen.uniform(1.72,2.36) if not stress else gen.uniform(2.15,2.68)
        else:
            cat[interior]=-1
            gap=gen.uniform(.29,.53)
            speed=gen.uniform(1.94,2.47) if not stress else gen.uniform(2.35,2.68)
        x[m.bound:]+=np.array([4.5+gap,*gen.uniform(-.67,.67,2)])
        v=np.zeros_like(x)
        v[m.bound:]=np.array([(1 if miss else -1)*speed,*gen.uniform(-.34,.34,2)])
        ang=1.0 if stress else .62
        mat=rotation(gen.uniform(-ang,ang,3))
        x,v=x@mat.T,v@mat.T
        # Camera-rig calibration and external appearance are independent of the interior alternatives.
        err=np.zeros_like(v)
        err[m.bound:]=gen.uniform(-1.,1.,3)*(.32 if stress else .23)
        impulse=np.zeros_like(v)
        if stage==13:
            impulse[m.bound:]=gen.uniform(-1.,1.,3)*(.21 if stress else .145)
        rows.append(dict(x=x,v=v,mass=mass,materials=materials,category=cat,error=err,impulse=impulse,layout=shape))
    t={k:torch.as_tensor(np.stack([r[k] for r in rows]),device=m.device) for k in rows[0]}
    if stage==13:
        initial={k:t[k] for k in ("x","v","mass","materials","category")}
        initial["absent"]=torch.zeros((count,m.e),dtype=torch.bool,device=m.device)
        public=dict(initial,v=initial["v"]+t["error"])
        return public,initial,t["impulse"],t["layout"],t["error"]
    public={k:t[k] for k in ("x","v","mass","materials")}
    public["shell"]=t["category"]
    initial=hypotheses(m,public)
    return public,initial,None,t["layout"],t["error"]


def generate3(m,stage,group,start,count):
    public,initial,kick,layout,err=scene(m,stage,group,start,count)
    y=reference(m,initial,kick)
    if group=="miss":
        assert not y["impulse"].any() and not ((y["first"]>0)&(y["first"]<=STEPS)).any()
    else:
        assert (y["hit"]<=STEPS).all()
    if stage==14:
        assert (y["x"][:,0].reshape(-1,4,m.n,3)==public["x"][:,None]).all()
        assert torch.equal(y["v"][:,0],public["v"].repeat_interleave(4,0))
        assert torch.all(public["mass"]==1.18)
    return dict(public=public,truth={k:y[k] for k in ("x","v","energy","first","hit","impulse","overlap","contact")},
                layout=layout,bias=err,kick=kick if kick is not None else torch.zeros_like(err))
