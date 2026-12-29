"""A local change of discretization in the same volume.

Split unit exterior-to-exterior target links in series. Keep original endpoints, body thickness,
contact sites, dimensions and the diagonal bracing. The new movable quadrature sites are never observed.
"""
import copy
import torch
import numpy as np
from bodies10 import Mesh3
from common import numpy,solid,estimate
from scenes import prepare,oracle
from memory22 import sequential,restore,clone_state,alter,suffix,drive,T


class SplitMesh(Mesh3):
    def __init__(self,m):
        self.old=m
        self.device=m.device
        self.parts=torch.where((m.b<m.bound)&(m.rest==1.)&~m.mask[m.a]&~m.mask[m.b])[0]
        self.count_new=len(self.parts)
        self.bound=m.bound+self.count_new
        self.n=m.n+self.count_new
        self.right=torch.arange(self.n,device=m.device)>=self.bound
        self.original=torch.arange(m.n,device=m.device)+self.count_new*m.right.long()
        self.i,self.j=self.original[m.i],self.original[m.j]
        self.nc=m.nc
        self.p,self.q=m.a[self.parts],m.b[self.parts]
        self.middle=torch.arange(m.bound,self.bound,device=m.device)
        self.parent=torch.cat((torch.arange(m.e,device=m.device),self.parts))
        self.a=self.original[m.a[self.parent]]
        self.b=self.original[m.b[self.parent]]
        self.b[self.parts]=self.middle
        self.a[m.e:]=self.middle
        self.e=len(self.a)
        self.rest=m.rest[self.parent].clone()
        self.rest[self.parts]*=.5
        self.rest[m.e:]*=.5
        self.split=self.rest<1.
        self.ref=self.interpolate(m.ref[None])[0]
        endpoints=torch.cat((self.a,self.b)).cpu().numpy()
        self.count=torch.as_tensor(np.bincount(endpoints,minlength=self.n),device=m.device,dtype=torch.float32)
        self.nmid=torch.as_tensor(np.bincount(torch.cat((self.p,self.q)).cpu().numpy(),minlength=m.n),
                                  device=m.device,dtype=torch.float32)
        assert (self.count>0).all() and torch.equal(self.ref[self.original],m.ref)
        assert (self.rest-(self.ref[self.a]-self.ref[self.b]).norm(dim=-1)).abs().max()<1.e-6

    def interpolate(self,q):
        m=self.old
        mid=.5*(q[:,self.p]+q[:,self.q])
        return torch.cat((q[:,:m.bound],mid,q[:,m.bound:]),1)

    def collapse(self,z):
        q=z[:,:self.old.e].clone()
        q[:,self.parts]=torch.minimum(z[:,self.parts],z[:,self.old.e:])
        return q

    def history(self,w,initial):
        if w.neighbors is None:
            return None
        # No current state substituted for absent past values. Rebuild neighbor features per historical time.
        old=w.neighbors[:,self.parent]
        seq=[]
        for j in range(4):
            strain=old[:,:,j,0]/8.
            speed=torch.where(self.split,old[:,:,j,1]*.5,old[:,:,j,1])
            live=initial>w.step-4+j
            degree=self.neighborhood(torch.ones_like(strain),live)
            average=self.neighborhood(strain,live)
            seq.append(torch.stack((old[:,:,j,0],speed,(average[:,self.a]+average[:,self.b])*4.,
                         2.-degree[:,self.a]-degree[:,self.b],self.rest[None].expand_as(strain)-1.),-1))
        return torch.stack(seq,2)


def refine(g,w):
    if w.step not in (0,T) or not w.m is g.old:
        raise ValueError("Wrong source mesh")
    m=g.old
    z=copy.copy(w)
    z.m=g
    z.x=g.interpolate(w.x)
    z.v=g.interpolate(w.v)
    # Allocate 1/8 of a model mass unit to each new quadrature point. Take half from each endpoint.
    delta=.125
    oldmass=w.mass-.5*delta*g.nmid[None]
    new=oldmass.new_full((len(oldmass),g.count_new),delta)
    z.mass=torch.cat((oldmass[:,:m.bound],new,oldmass[:,m.bound:]),1)
    assert float(z.mass.min())>0.
    mass=(z.mass.double().sum(1)-w.mass.double().sum(1)).abs()
    # Interpolation conserves linear momentum. Recover missing spin by a minimal rigid twist of new sites.
    p=z.x[:,g.middle].double()
    rel=p-p.mean(1,keepdim=True)
    xx=delta*rel.transpose(1,2)@rel
    I=xx.diagonal(dim1=1,dim2=2).sum(1)[:,None,None]*torch.eye(3,device=m.device,dtype=torch.double)-xx
    lost=w.l()-z.l()
    solution=torch.linalg.solve_ex(I,lost)
    if solution.info.any():
        raise ValueError("Singular midpoint inertia")
    rot=torch.linalg.cross(solution.result[:,None].expand_as(rel),rel)
    z.v[:,g.middle]+=rot.float()
    dp=(z.p()-w.p()).norm(dim=1)/w.scale
    dl=(z.l()-w.l()).norm(dim=1)/(w.scale*w.span)
    center=lambda q:(q.x.double()*q.mass.double()[...,None]).sum(1)/q.mass.double().sum(1)[:,None]
    dc=(center(z)-center(w)).norm(dim=1)
    if max(float(q.max()) for q in (mass,dp,dl,dc))>1.e-5:
        raise RuntimeError("Conservation constraint failed at refinement")
    # The mass quadrature changes kinetic energy. Record and debit the exact change separately.
    energy=z.kin()-w.kin()
    z.net_kin=w.net_kin+energy
    z.mat=w.mat[:,g.parent].clone()
    z.mat[:,:,4]*=torch.where(g.split,2.,1.)
    z.first=w.first[:,g.parent].clone()
    z.live=w.live[:,g.parent].clone()
    assert torch.equal(g.collapse(z.first),w.first)
    z.neighbors=g.history(w,z.first)
    z.lastforce=None
    z.frames={}
    z.mark()
    z.events=[]
    z.trace=[]
    for k in ("paid_p","paid_l","fault","res","work","hit","gap","impulse"):
        setattr(z,k,getattr(w,k).clone())
    # A split link transmits tension through its midpoint. When a parent is dead both children are dead.
    assert not ((~w.live[:,g.parts])&z.live[:,m.e:]).any()
    fields=dict(mass=mass,center=dc,angular=dl,linear=dp,energy_change=energy,
                spin=rot.norm(dim=2).amax(1),dead_mid=(~w.live[:,g.parts]).sum(1))
    return z,fields


def evaluate(g,y,ref):
    b=g.old.bound
    dx=(y["x"][:,:,:b]-ref["x"][:,:,:b]).norm(dim=-1)
    dv=(y["v"][:,:,:b]-ref["v"][:,:,:b]).norm(dim=-1)
    first=g.collapse(y["first"]) if y["first"].size(1)==g.e else y["first"]
    true=g.collapse(ref["first"])
    test=g.old.b<b
    t=(true[:,test]>80)&(true[:,test]<=160)
    p=(first[:,test]>80)&(first[:,test]<=160)
    return dict(position=dx.mean((1,2)),velocity=dv.mean((1,2)),last=dx[:,-1].mean(1),
                true=t.sum(1),pred=p.sum(1),matched=(p&t).sum(1))


def experiment(app,panel,split,start,n):
    m,rig,_,p,d,images=prepare(app,split,"geometry",panel,start,n)
    g=SplitMesh(m)
    _,est=estimate(app,m,rig,p,images)
    net=solid(app)
    control=drive(m,p)
    fine={t:g.interpolate(dv) for t,dv in control.items()}
    # Independent fully refined start, to expose the gap to the adaptively discretized reference.
    def from_start(z,model):
        w=m.world(p,model,z["material"],z["absent"])
        w,_=refine(g,w)
        w.advance(80)
        return suffix(g,w,fine)
    truth=oracle(d)
    allfine=from_start(truth,None)
    ref,account=refine(g,sequential(m,p,truth,None))
    adaptive=suffix(g,ref,fine)
    prefix=sequential(m,p,est,net)
    snapped=clone_state(prefix)
    world,ledger=refine(g,prefix)
    keep=suffix(g,world,fine)
    lost=restore(m,p,est,net,snapped)
    alter(m,lost,"heal")
    lost,_=refine(g,lost)
    heal=suffix(g,lost,fine)
    coarse=suffix(m,prefix,control)
    early=from_start(est,net)
    scores=dict(ledger)
    for r,target in (("adaptive",adaptive),("allfine",allfine)):
        for a,y in (("fine",keep),("heal",heal),("coarse",coarse),("early",early)):
            scores.update({r+"_"+a+"_"+k:v for k,v in evaluate(g,y,target).items()})
    scores["domain_shift"]=evaluate(g,adaptive,allfine)["position"]
    scores["reference_energy_change"]=account["energy_change"]
    scores["reference_dead_mid"]=account["dead_mid"]
    res=max(float(v["residual"].max()) for v in (adaptive,allfine,keep,heal,coarse,early))
    return {k:numpy(v) for k,v in scores.items()},dict(paths=6,residual=res,before=m.bound,after=g.bound,
                split_edges=g.count_new,total_edges=g.e,initial_edges=m.e)
