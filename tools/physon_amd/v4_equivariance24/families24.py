"""Disjoint, exterior-matched independent synthetic objects. The runtime does not import this module."""
import torch
import numpy as np
from common import SHAPES
from scenes import population,image_seed
from world24 import probe
from probe16 import expose,PULSE
from generators import heterogeneity

SPACE=2026242601
STAGES=("demo","bench","development","fit","validation","calibration","confirmation","repeat","expansion","expval","expcal","inspect","final","controls")
CASES=("base","cross","tie","trio","quad","five","long","noise","near","twins","none","one","more","irregular","mixed","ambiguous")
SHAPE=(0,1,2,3,4)
KIND=dict(base=2,cross=2,tie=2,trio=3,quad=4,five=5,long=4,noise=3,near=2,twins=2,none=3,
          one=1,more=6,irregular=3,mixed=3,ambiguous=2)
DEFAULT_GEO=dict(long=4,irregular=6)


def material(mode,rng):
    k=KIND[mode]
    if mode=="base":
        return rng.uniform([[.055,.74],[.80,.28]],[[.19,.95],[.95,.50]])
    if mode=="cross":
        return rng.uniform([[.75,.68],[.04,.02]],[[.99,.99],[.24,.20]])
    if mode in ("tie","near","twins","ambiguous"):
        h=rng.uniform(.16,.86)
        v=rng.uniform(.07,.27)
        a=rng.uniform(.72,.97)
        other=h if mode!="near" else h+rng.uniform(-.012,.012)
        if mode=="twins":
            return np.array([[h,v],[h,v]])
        if mode=="ambiguous":
            return np.array([[h,v],[h+.001,v+.001]])
        return np.array([[h,v],[other,a]])
    if k==1:
        return rng.uniform(.14,.86,(1,2))
    # Randomized axes, not fixed material indices, determine the attributes.
    axes=np.arange(k)
    hard=.055+.89*(rng.permutation(axes)+rng.uniform(.05,.95,k))/k
    tough=.055+.89*(rng.permutation(axes)+rng.uniform(.02,.98,k))/k
    return np.stack((hard,tough),1)


def split_field(x,k,rng):
    # Independent of material row positions, hardness and the visible shell partitions.
    if k==1:
        return np.ones((len(x),1),np.float32)
    directions=rng.normal(size=(3,k))
    directions/=np.linalg.norm(directions,axis=0,keepdims=True)
    centers=rng.uniform(-1.05,1.05,size=(k,3))
    distance=((x[:,None]-centers[None])**2).sum(2)
    logits=(x@directions)*1.65 + rng.normal(0.,.63,k)[None]-.40*distance
    logits+=.6*np.sin(1.7*(x@rng.normal(size=(3,k))))+rng.normal(0,.14,(len(x),k))
    e=np.exp(logits-logits.max(1,keepdims=True))
    return (e/e.sum(1,keepdims=True)).astype(np.float32)


def public_and_hidden(m,stage,mode,start,n):
    k=KIND[mode]
    uid=[SPACE,STAGES.index(stage),CASES.index(mode),*m.shape,0]
    p,d=population(m,uid,start,n)
    shell=p["shell"].cpu().numpy().copy()
    xyz=m.xyz.cpu().numpy()
    surface=m.ref[:m.bound].cpu().numpy()
    fid=m.faces.cpu().numpy()
    co=m.core.cpu().numpy()
    binary=d["field"].cpu().numpy()
    table=[]
    fractions=[]
    permutations=[]
    for j in range(n):
        i=j+start
        g=np.random.default_rng([*uid,i,299])
        desc=material(mode,g)
        if k!=2:
            normal=g.normal(size=3)
            s=surface[fid]@normal
            ordered=np.argsort(s)
            label=g.permutation(k)[np.arange(len(ordered))*k//len(ordered)]
            shell[2*j:2*j+2,fid[ordered]]=label
            shell[2*j:2*j+2,m.bound:]=g.integers(k)
        # One independent arbitrary external vocabulary per family; hard ties do not get a special order.
        order=g.permutation(k)
        inv=np.argsort(order)
        row=shell[j*2].copy()
        row[row>=0]=inv[row[row>=0]]
        shell[j*2:j*2+2]=row
        table.extend([desc[order],desc[order]])
        for variant in (0,1):
            if k==2:
                r=binary[2*j+variant]
                mu=np.stack((1.-r,r),1)
            else:
                mu=split_field(xyz,k,np.random.default_rng([*uid,i,variant,446]))
            fractions.append(mu[:,order])
            perm=g.permutation(k)
            if k>1 and (perm==np.arange(k)).all():
                perm=np.roll(perm,1)
            permutations.append(perm)
    p["shell"]=torch.as_tensor(shell,device=m.device)
    p["materials"]=torch.as_tensor(np.stack(table),device=m.device,dtype=torch.float32)
    hidden=dict(prob=torch.as_tensor(np.stack(fractions),device=m.device),absent=d["gap"])
    assert not ((p["shell"][:,co]!=-1).any()) and all(torch.equal(z[::2],z[1::2]) for z in p.values())
    return p,hidden,torch.as_tensor(np.stack(permutations),device=m.device),uid


def acquire(app,stage,mode,start,n,geo=None):
    if stage in ("fit","validation","calibration") and (KIND[mode]>3 or geo not in (None,0,1,2,3)):
        raise ValueError("Primary training excludes larger geometry or material counts")
    code=DEFAULT_GEO.get(mode,0) if geo is None else geo
    m,rig,_=app.app.primary.domain(SHAPES[code])
    p,z,perm,uid=public_and_hidden(m,stage,mode,start,n)
    acq,err=probe(m,p,None,z)
    images=[]
    for i,t in enumerate(PULSE):
        im=expose(rig,acq[:,i].contiguous(),t,image_seed(uid,start,712+i),mode in ("noise","irregular"))
        if mode=="none":
            from rig13 import ImageSet
            im=ImageSet(t,torch.zeros_like(im.rgb),torch.zeros_like(im.z))
        images.append(im)
    return m,rig,p,images,z,perm,err
