"""Ground-truth construction. Prediction code never imports this module."""
import numpy as np
import torch
from common import SHAPES
from bodies10 import rotation
from generators import heterogeneity, flexure
from grid19 import probe
from probe16 import expose, PULSE

# Each independent key includes the split, track, panel and family index. Never a training seed.
SPACE=2026122923
SPLIT=("bench","pilot","fit","cal","demo","test","repeat","stressdev","fit2","cal2","verify","resolution","controls")
TRACK=("world","events","breaks","ensemble","geometry","glass")
PANELS=("base","short","medium","square","long","thick","joint","noise","occluded","blank","glitch","late","unload","ood","mild")
CODES={"short":1,"medium":2,"square":3,"long":4,"thick":5,"joint":6}


def key(split,track,panel):
    return [SPACE,SPLIT.index(split),TRACK.index(track),PANELS.index(panel)]


def image_seed(identity,start,salt):
    return int(np.random.SeedSequence([*identity,start,salt]).generate_state(1)[0])


def population(m,identity,start,n):
    panel=PANELS[identity[-1]]
    stress=panel in ("joint","ood")
    core=m.core.cpu().numpy()
    xyz=m.ref.cpu().numpy()
    c,a,b=[k.cpu().numpy() for k in (m.xyz,m.u,m.w)]
    items=[]
    for i in range(start,start+n):
        g=np.random.default_rng([*identity,i,10])
        axis=int(g.integers(3))
        label=xyz[:m.bound,axis]>g.uniform(-.48,.48)
        if g.random()<.5:
            label=~label
        category=np.r_[label.astype(np.int64),np.full(m.n-m.bound,g.integers(2),np.int64)]
        category[core]=-1
        table=np.array([[g.uniform(.055,.19),g.uniform(.74,.95)],
                        [g.uniform(.80,.95),g.uniform(.28,.50)]],np.float32)
        x=xyz.copy()
        x[m.bound:]+=np.array([(m.shape[0]-1)*.5+2.+g.uniform(.32,.64),*g.uniform(-.65,.65,2)])
        v=np.zeros_like(x)
        speed=g.uniform(2.22,2.60) if stress else g.uniform(1.82,2.40)
        if panel=="mild":
            speed=g.uniform(.95,1.5)
        v[m.bound:]=np.array([-speed,*g.uniform(-.31,.31,2)])
        r=rotation(g.uniform(-.64,.64,3))
        for twin in range(2):
            draw=np.random.default_rng([*identity,i,11,twin])
            field,gap=heterogeneity(c,a,b,draw,stress)
            items.append(dict(x=x@r.T,v=v@r.T,shell=category,materials=table,
                              mass=np.full(m.n,1.18,np.float32),field=field,gap=gap))
    values={k:torch.as_tensor(np.stack([r[k] for r in items]),device=m.device) for k in items[0]}
    p={k:values.pop(k) for k in ("x","v","shell","materials","mass")}
    m.validate(p)
    assert all(torch.equal(z[::2],z[1::2]) for z in p.values())
    return p,values


@torch.no_grad()
def prepare(app,split,track,panel,start,n):
    identity=key(split,track,panel)
    m,rig,cut=app.primary.domain(SHAPES[CODES.get(panel,0)])
    p,d=population(m,identity,start,n)
    acq,res=probe(m,p,truth=d)
    assert not (res>2.e-5).any()
    noise=panel in ("noise","joint","ood")
    survey=[expose(rig,acq[:,i].contiguous(),t,image_seed(identity,start,100+i),noise)
            for i,t in enumerate(PULSE)]
    return m,rig,cut,p,d,survey


def oracle(d):
    return dict(material=d["field"],absent=d["gap"])
