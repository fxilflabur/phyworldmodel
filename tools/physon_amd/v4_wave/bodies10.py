"""Finite 3-D particle bodies. Positions, velocities, mass and public material descriptors only."""
from dataclasses import dataclass
import numpy as np
import torch

SHAPES=((6,5,5),(3,4,3))
DT=.01
STEPS=160
TAIL=16
DIMS=3


class Mesh3:
    def __init__(self,device="cpu"):
        self.device=torch.device(device)
        p=[]
        for shape in SHAPES:
            a=np.indices(shape).reshape(3,-1).T.astype(np.float32)
            p.append(a-a.mean(0))
        self.bound=len(p[0])
        self.n=sum(map(len,p))
        x=np.concatenate(p)
        u,v=np.triu_indices(self.n,1)
        interior=((u<self.bound)==(v<self.bound))
        dist=np.linalg.norm(x[u]-x[v],axis=1)
        local=interior&(dist<1.8)
        def to(a):
            return torch.tensor(a,device=device)
        self.ref=to(x)
        self.a,self.b=to(u[local]),to(v[local])
        self.i,self.j=to(u[~interior]),to(v[~interior])
        self.rest=to(dist[local])
        self.e,self.nc=len(self.a),len(self.i)
        self.count=to(np.bincount(np.r_[u[local],v[local]],minlength=self.n)).float()
        assert self.nc==self.bound*(self.n-self.bound) and self.count.max()==26
        self.right=to(np.arange(self.n)>=self.bound)

    def scatter(self,q,s,t):
        net=q.new_zeros(len(q),self.n,3)
        net.index_add_(1,s,q)
        net.index_add_(1,t,-q)
        return net

    def neighborhood(self,z,live):
        values=z*live
        out=z.new_zeros(len(z),self.n)
        out.index_add_(1,self.a,values)
        out.index_add_(1,self.b,values)
        return out/self.count

    def geometry(self,x,v,s,t):
        dx=x[:,t]-x[:,s]
        dist=dx.norm(dim=-1).clamp_min(1.e-6)
        unit=dx/dist[...,None]
        speed=((v[:,t]-v[:,s])*unit).sum(-1)
        return dist,unit,speed


def rotation(z):
    a,b,c=z
    x=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
    y=np.array([[np.cos(b),0,np.sin(b)],[0,1,0],[-np.sin(b),0,np.cos(b)]])
    r=np.array([[np.cos(c),-np.sin(c),0],[np.sin(c),np.cos(c),0],[0,0,1]])
    return (x@y@r).astype(np.float32)


def cases(m,group,start,n):
    """Generate full-thickness multi-material bodies and off-axis initial conditions."""
    num={"fit":0,"dev":1,"cal":2,"main":3,"miss":4,"stress":5,"example":6}[group]
    xyz=m.ref.cpu().numpy()
    result=[]
    for idx in range(start,start+n):
        r=np.random.default_rng([2026129700+num,idx])
        layout=idx%4 if group!="stress" else 4+idx%2
        left,right=xyz[:m.bound],xyz[m.bound:]
        if layout<3:
            kind=left[:,layout]>r.uniform(-.7,.7)
        elif layout==3:
            kind=np.max(abs(left),axis=1)<1.7
        elif layout==4:
            kind=(left[:,0]+.6*left[:,1]-.65*left[:,2])>r.uniform(-.7,.7)
        else:
            kind=np.linalg.norm(left,axis=1)<r.uniform(1.45,2.25)
        if r.uniform()<.5:
            kind=~kind
        projectile=r.integers(0,2)
        category=np.r_[kind.astype(np.int64),np.full(len(right),projectile,dtype=np.int64)]
        # Continuous material class descriptors, shared within each material.
        table=np.array([[r.uniform(.04,.25),r.uniform(.66,.96)],
                        [r.uniform(.72,.96),r.uniform(.22,.50)]],np.float32)
        mass=1.+.4*table[category,0]
        x=xyz.copy()
        x[m.bound:]+=np.array([4.5+r.uniform(.28,.88),r.uniform(-.78,.78),r.uniform(-.87,.87)])
        v=np.zeros_like(x)
        speed=r.uniform(1.25,2.35) if group!="stress" else r.uniform(2.05,2.65)
        v[m.bound:]=np.array([(-1 if group!="miss" else 1)*speed,r.uniform(-.33,.33),r.uniform(-.41,.41)])
        matrix=rotation(r.uniform(-.65,.65,3))
        # All dimensions remain free. Common translation of the centre of mass is not removed.
        x=x@matrix.T
        v=v@matrix.T
        result.append(dict(x=x,v=v,category=category,materials=table,mass=mass,layout=layout))
    return {k:torch.as_tensor(np.stack([q[k] for q in result]),device=m.device) for k in result[0]}


def model_inputs(d):
    return {k:d[k].clone() for k in ("x","v","category","materials","mass")}


def ids(m,d):
    cat=d["category"]
    return cat[:,m.a]+cat[:,m.b],cat[:,m.i]+cat[:,m.j]


def truth_table(material):
    """Independent synthetic constitutive parameters, never passed to a learned transition."""
    a,b=material[:,(0,0,1)],material[:,(0,1,1)]
    h=.5*(a[...,0]+b[...,0])
    toughness=.5*(a[...,1]+b[...,1])
    mismatch=(a[...,0]-b[...,0]).abs()
    modulus=19.+35.*h-7.*mismatch
    threshold=(.038+.090*toughness)*(1.-.4*mismatch)
    rigidity=145.+100.*h-20.*mismatch
    dashpot=3.2+3.*toughness
    viscosity=.22+.44*toughness
    return torch.stack((modulus,threshold,rigidity,dashpot,viscosity),-1)


def gather(table,index):
    return torch.gather(table,1,index[...,None].expand(-1,-1,table.shape[-1]))


def reference_response(table,features):
    # The mean of the last four strains affects high-rate loading, never future geometry.
    modulus,threshold,_,_,viscosity=table.unbind(-1)
    strain=features[:,:,-1,0]/8.
    mean=features[:,:,:,0].mean(2)/8.
    delta=(strain-mean).clamp(-.05,.05)
    k=modulus*(1.+.65*strain.abs().clamp_max(.35)+.85*delta)
    critical=threshold*(1.+.70*delta)
    return k,critical,viscosity


def kinetic(v,mass):
    return .5*(v.square().sum(-1)*mass).double().sum(1)


def public_frame(m,x,v,live):
    length,u,op=m.geometry(x,v,m.a,m.b)
    strain=length/m.rest-1.
    surround=m.neighborhood(strain,live)
    degree=m.neighborhood(torch.ones_like(strain),live)
    feat=torch.stack((strain*8.,op*.8,(surround[:,m.a]+surround[:,m.b])*4.,
                      (2.-degree[:,m.a]-degree[:,m.b]),m.rest[None].expand_as(strain)-1.),-1)
    return feat,strain,u,op
