"""Seeded blind and development populations; not imported by the predictive runtime."""
import numpy as np
import torch
from bodies10 import rotation
from volume13 import reference,STEPS
from matter16 import Interior,frame_basis,lab

NAMESPACE=2026177300
GROUPS=("fit","dev","cal","main","miss","stress","demo")
SIZES={15:(1536,128,64,256,64,128,32),16:(2048,64,64,256,64,128,16)}


def heterogeneity(c,a,b,s,stress):
    # A continuous concentration per point, plus independent local inclusions.
    center=s.uniform([-1.0,-.8,-.8],[1.,.8,.8])
    normal=s.normal(size=3)
    normal/=np.linalg.norm(normal)
    t=(c-center)@normal
    if stress:
        field=np.sin(t*2.3+s.uniform(-.4,.4))+.8*np.cos(2*c[:,0]+c[:,1]-c[:,2])
        field+=.35*np.prod(c,axis=1)+s.normal(size=len(c))*.13
    else:
        field=.9*t+s.normal()*.55+s.normal(size=len(c))*.085
        for k in range(3):
            r2=((c-s.uniform(-1.2,1.2,3))**2).sum(-1)
            field+=s.normal()*.9*np.exp(-r2/s.uniform(.4,1.8))
    material=(.5+.465*np.tanh(field*1.42)).astype(np.float32)
    # Geometry and location are never exported to the forecaster.
    if not stress:
        axis=s.integers(0,3)
        distance=c[:,axis]-s.choice([-.96,0.,.96] if axis==0 else [-.5,.5])
    else:
        direction=s.normal(size=3)
        direction/=np.linalg.norm(direction)
        distance=c@direction-s.uniform(-.55,.55)+.20*np.cos(2.*c[:,0]+c[:,1])
    patch=(c[a]+c[b])*.5-s.uniform(-.55,.55,3)
    across=distance[a]*distance[b]<0.
    disk=np.linalg.norm(patch,axis=1)<s.uniform(1.15,2.25)
    missing=(across&disk&(s.uniform(size=len(a))>.075)) | (s.uniform(size=len(a))<.004)
    return material,missing


def flexure(ref,rng,mode,hard=False):
    center=ref-ref.mean(0)
    u,v,w=center.T
    axis=rng.normal(size=3)
    axis/=np.linalg.norm(axis)
    spin=np.cross(axis,center)
    if mode==0:
        motion=np.stack((-.55*u*v,u*u-.28*v*v,.21*u*w),1)
    elif mode==1:
        motion=np.stack((.10*(v*v-w*w),-u*w,u*v),1)
    elif mode==2:
        distance=((center-rng.uniform(-1.75,1.75,3))**2).sum(-1)
        motion=np.exp(-distance[:,None]*.38)*rng.normal(size=(1,3))
    elif mode==3:
        motion=np.stack((v*w,.6*(v*v-u*u),u*v),1)
    elif mode==4:
        motion=np.stack((np.sin(1.6*u+w),np.cos(v-.4*u)*w,u*w-.7*u*v),1)
    else:
        motion=np.stack((u*np.sign(w),u*(v*v-1.),np.sin(.6*u*v+w)),1)
    motion=motion@rotation(rng.uniform(-1.,1.,3)).T
    motion-=motion.mean(0)
    mag=rng.uniform(.16,.245) if not hard else rng.uniform(.22,.29)
    field=motion*(mag/np.sqrt(np.mean((motion**2).sum(-1))))
    spin*=rng.uniform(.025,.068) if not hard else rng.uniform(.055,.085)
    return (field+spin).astype(np.float32)


def batch(m,stage,group,start,n):
    g=GROUPS.index(group)
    assert 0<=start<start+n<=SIZES[stage][g]
    hidden=stage==16
    stress=group=="stress"
    miss=group=="miss"
    geom=Interior(m)
    points=m.ref.cpu().numpy()
    left=points[:m.bound]
    core=geom.core.cpu().numpy()
    inside=geom.xyz.cpu().numpy()
    a,b=geom.a.cpu().numpy(),geom.b.cpu().numpy()
    items=[]
    for i in range(start,start+n):
        rng=np.random.default_rng([NAMESPACE,stage,g,i])
        shape=i%4 if not stress else 4+i%2
        axis=int(rng.integers(3))
        labels=(left[:,axis]>rng.uniform(-.5,.5))
        if rng.uniform()<.5:
            labels=~labels
        category=np.r_[labels.astype(np.int64),np.full(36,rng.integers(2),dtype=np.int64)]
        if hidden:
            category[core]=-1
        table=np.array([[rng.uniform(.055,.19),rng.uniform(.74,.95)],
                        [rng.uniform(.8,.95),rng.uniform(.28,.50)]],np.float32)
        x=points.copy()
        gap=rng.uniform(1.30,1.65) if not hidden else rng.uniform(.32,.64)
        x[m.bound:]+=np.array([4.5+gap,*rng.uniform(-.65,.65,2)])
        v=np.zeros_like(x)
        speed=rng.uniform(1.82,2.4) if not stress else rng.uniform(2.25,2.65)
        v[m.bound:]=np.array([(1 if miss else -1)*speed,*rng.uniform(-.31,.31,2)])
        scale=.64 if not stress else .98
        mat=rotation(rng.uniform(-scale,scale,3))
        x,v=x@mat.T,v@mat.T
        bias=np.zeros_like(v)
        impulse=np.zeros_like(v)
        if not hidden:
            bias[m.bound:]=rng.uniform(-.21,.21,3)
            if not miss:
                impulse[:m.bound]=flexure(left,rng,shape,stress)@mat.T
                impulse[m.bound:]=rng.uniform(-.13,.13,3)
        for k in range(2 if hidden else 1):
            row=dict(x=x,v=v,category=category,mass=np.full(len(x),1.18,np.float32),materials=table,
                     layout=shape,impulse=impulse,bias=bias)
            if hidden:
                draw=np.random.default_rng([NAMESPACE+1000,g,i,k])
                row["field"],row["gap"]=heterogeneity(inside,a,b,draw,stress)
            items.append(row)
    d={k:torch.tensor(np.stack([u[k] for u in items]),device=m.device) for k in items[0]}
    public={k:d[k] for k in ("x","v","mass","materials")}
    if hidden:
        public["shell"]=d["category"]
        assert all(torch.equal(z[::2],z[1::2]) for z in public.values())
    else:
        public["category"]=d["category"]
        public["absent"]=torch.zeros((n,m.e),device=m.device,dtype=torch.bool)
    return public,d


def targets(y):
    return {k:y[k] for k in ("x","v","energy","first","contact","hit","impulse","overlap")}


@torch.no_grad()
def make15(m,group,start,n):
    initial,d=batch(m,15,group,start,n)
    ref=reference(m,initial,d["impulse"])
    assert not ref["violations"].any()
    if group=="miss":
        assert not ref["impulse"].any() and not (ref["first"]<=STEPS).any()
    else:
        assert (ref["hit"]<=STEPS).all()
    return dict(prior=dict(initial,v=initial["v"]+d["bias"]),truth=targets(ref),layout=d["layout"],
                kick=d["impulse"])


@torch.no_grad()
def make16(m,group,start,n,impact=True):
    public,d=batch(m,16,group,start,n)
    g=Interior(m)
    out=dict(prior=public,material=d["field"],gap=d["gap"],layout=d["layout"][::2])
    if impact:
        w=g.chamber(public,None,d["field"],d["gap"])
        y=w.finish()
        assert not y["violations"].any()
        if group=="miss":
            assert not y["impulse"].any() and not ((y["first"]>0)&(y["first"]<=STEPS)).any()
        else:
            assert (y["hit"]<=STEPS).all()
        out.update(truth=targets(y))
    return out
