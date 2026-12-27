"""Causal three-dimensional stepper. Only the reference may apply unpublished impulses."""
from dataclasses import dataclass
import torch
from bodies10 import (Mesh3,DT,STEPS,ids,gather,public_frame,kinetic,truth_table,reference_response)

DATES=(8,20,32,44,56,68,80,96)
FIELDS={"x","v","category","materials","mass","absent"}


def state_ok(m,state):
    if set(state)!=FIELDS:
        raise ValueError("Invalid or privileged input to the physical transition")
    b=len(state["x"])
    for name,shape in dict(x=(b,m.n,3),v=(b,m.n,3),category=(b,m.n),
                           materials=(b,2,2),mass=(b,m.n),absent=(b,m.e)).items():
        v=state[name]
        if tuple(v.shape)!=shape or not torch.isfinite(v).all() or v.device!=m.ref.device:
            raise ValueError("Physical input "+name)
    if state["absent"].dtype!=torch.bool or state["category"].dtype!=torch.long:
        raise ValueError("Invalid types")
    if not ((state["category"]>=0)&(state["category"]<=1)).all() or state["mass"].min()<=0:
        raise ValueError("Invalid material type or mass")


class Chamber:
    """World with explicit measurement jumps, work and impulse ledgers, and persistent bonds."""
    def __init__(self,m,state,net):
        state_ok(m,state)
        self.m=m
        self.net=net
        self.x=state["x"].clone()
        self.v=state["v"].clone()
        self.mass=state["mass"]
        self.init=self.kin()
        self.p0=self.p()
        self.l0=self.l()
        self.paid_p=torch.zeros_like(self.p0)
        self.paid_l=torch.zeros_like(self.l0)
        self.net_kin=torch.zeros_like(self.init)
        self.work=torch.zeros_like(self.init)
        self.scale=(self.mass*self.v.norm(dim=-1)).sum(1).clamp_min(1.)
        self.span=self.x.norm(dim=-1).amax(1)
        struct,contact=ids(m,state)
        table=truth_table(state["materials"]) if net is None else net.encode(state["materials"])
        self.mat=gather(table,struct)
        pair=gather(table,contact)
        self.spring=pair[...,2]
        self.damping=pair[...,3]
        self.live=~state["absent"]
        self.first=self.live.float()*(STEPS+1.)
        self.hit=self.x.new_full((len(self.x),),STEPS+1.)
        self.gap=torch.zeros_like(self.hit)
        self.impulse=torch.zeros_like(self.hit)
        self.res=self.x.new_zeros(6)
        self.fault=torch.zeros(6,dtype=torch.long,device=m.device)
        self.neighbors=None
        self.step=0
        self.frames={}
        self.mark()
        self.events=[]
        self.trace=[]
        self.lastforce=None

    def kin(self):
        return kinetic(self.v,self.mass)

    def p(self):
        return (self.mass[...,None]*self.v).double().sum(1)

    def l(self):
        return (self.mass[...,None]*torch.linalg.cross(self.x,self.v)).double().sum(1)

    def mark(self):
        self.frames[self.step]=(self.x,self.v,self.kin())

    def assimilate(self,dx,dv):
        if dx.shape!=self.x.shape or dv.shape!=self.v.shape or self.step not in DATES:
            raise ValueError("Invalid measurement jump")
        if self.events and self.events[-1][0]>=self.step:
            raise ValueError("Packet time was already used")
        before=(self.p(),self.l(),self.kin())
        self.x=self.x+dx
        self.v=self.v+dv
        dp,dl,de=self.p()-before[0],self.l()-before[1],self.kin()-before[2]
        self.paid_p+=dp
        self.paid_l+=dl
        self.net_kin+=de
        self.events.append((self.step,torch.stack((dx.norm(dim=-1).mean(1),dv.norm(dim=-1).mean(1),
                                                  dp.norm(dim=-1),dl.norm(dim=-1),de),-1)))
        self.mark()

    def advance(self,stop):
        if not self.step<stop<=STEPS:
            raise ValueError("Forward time required")
        m=self.m
        mass=self.mass
        for k in range(self.step,stop):
            x,v=self.x,self.v
            a,strain,unit,op=public_frame(m,x,v,self.live)
            if self.neighbors is None:
                self.neighbors=a[:,:,None].expand(-1,-1,4,-1).contiguous()
            else:
                self.neighbors=torch.cat((self.neighbors[:,:,1:],a[:,:,None]),2)
            fn=reference_response if self.net is None else self.net.response
            key,crit,vis=fn(self.mat,self.neighbors)
            pair=((key*strain+vis*op)*self.live)[...,None]*unit
            net=m.scatter(pair,m.a,m.b)
            dist,normal,speed=m.geometry(x,v,m.i,m.j)
            overlap=(1.-dist).clamp_min(0.)
            active=overlap>0.
            push=(self.spring*overlap-self.damping*speed).clamp_min(0.)*active
            force=net+m.scatter(-push[...,None]*normal,m.i,m.j)
            absolute=force.norm(dim=-1).sum(1)
            bal=force.sum(1).norm(dim=-1)/absolute.clamp_min(1.)
            tor=torch.linalg.cross(x,force).sum(1).norm(dim=-1)/(self.span*absolute).clamp_min(1.)
            e0=self.kin()
            self.v=v+DT*force/mass[...,None]
            self.x=x+DT*self.v
            power=(.5*DT*(v+self.v)*force).double().sum((1,2))
            self.work+=power
            scale=self.init.clamp_min(1.)
            e1=self.kin()
            self.res=torch.maximum(self.res,torch.stack([r.amax().float() for r in
                (bal,tor,(self.p()-self.p0-self.paid_p).norm(dim=-1)/self.scale,
                 (self.l()-self.l0-self.paid_l).norm(dim=-1)/(self.scale*self.span),
                 (e1-e0-power).abs()/scale,(e1-self.init-self.net_kin-self.work).abs()/scale)]))
            self.hit=torch.where(push.gt(0.).any(1)&(self.hit>STEPS),k+1.,self.hit)
            self.gap=torch.maximum(self.gap,overlap.amax(1))
            self.impulse=self.impulse+DT*push.sum(1)
            fail=self.live&(strain>crit)
            self.fault+=torch.stack([a.sum() for a in ((~self.live)&(pair!=0).any(-1),
                        (~active)&(push!=0),push<0,(~self.live)&fail,
                        (key<=0)|(crit<=0)|(vis<0),self.live&(self.first<=k))])
            self.first=torch.where(fail,k+1.,self.first)
            self.live=self.live&~fail
            self.step=k+1
            self.lastforce=force
            if self.step%4==0:
                self.trace.append(torch.stack((active.float().sum(1),push.sum(1),overlap.amax(1)),1))
                self.mark()

    def finish(self):
        if self.step<STEPS:
            self.advance(STEPS)
        x,v,energy=[torch.stack(row,1) for row in zip(*self.frames.values())]
        contact=torch.stack(self.trace,1)
        deltas=torch.stack([a for _,a in self.events],1) if self.events else self.init.new_zeros(len(x),0,5)
        finite=all(bool(z.isfinite().all()) for z in (x,v,energy,contact,self.res,deltas,self.impulse))
        if not finite or self.fault.any() or self.res.max()>2.e-5 or len(self.frames)!=41:
            raise RuntimeError(("Volume constraint",finite,self.fault.tolist(),self.res.tolist()))
        return dict(x=x,v=v,first=self.first,hit=self.hit,impulse=self.impulse,overlap=self.gap,energy=energy,
                    contact=contact,jumps=deltas,correction=self.net_kin,work=self.work,
                    residual=self.res,violations=self.fault,finite=True)


@torch.no_grad()
def reference(m,initial,kick=None):
    w=Chamber(m,initial,None)
    if kick is not None:
        w.advance(32)
        prior=w.frames[32]
        w.assimilate(torch.zeros_like(w.x),kick)
        # The impulse follows packet 32. The sensor and reported state at 32 precede it.
        w.frames[32]=prior
    return w.finish()


def masks(m):
    interior=((m.ref.abs()<m.ref.new_tensor([2.,1.75,1.75])).all(-1)&~m.right)
    hidden=interior|((m.ref.abs()<m.ref.new_tensor([.5,1.,.5])).all(-1)&m.right)
    gap=interior[m.a]&interior[m.b]&(m.ref[m.a,0]*m.ref[m.b,0]<0.)
    return interior,~hidden,gap


def hypotheses(m,public):
    # Each row expands into four candidates using only the common exterior and the published templates.
    if set(public)!={"x","v","shell","mass","materials"}:
        raise ValueError("Only exterior and motion priors may reach the hypothesis bank")
    core,_,seam=masks(m)
    if not (public["shell"][:,core]==-1).all():
        raise ValueError("No hidden material input")
    bits=torch.arange(4,device=m.device).repeat(len(public["x"]))
    shell=public["shell"].repeat_interleave(4,0)
    state={k:public[k].repeat_interleave(4,0) for k in ("x","v","mass","materials")}
    state.update(category=torch.where(core[None],bits[:,None]//2,shell),
                 absent=seam[None]&(bits[:,None]%2==1))
    return state


def expand(d,n):
    return {k:v.repeat_interleave(n,0) for k,v in d.items()}
