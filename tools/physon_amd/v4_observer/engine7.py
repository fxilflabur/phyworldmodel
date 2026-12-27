"""Streaming FT7 world. The state machine receives an action plan, prefix and current packets only."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from world4 import check_view,initial_history,balance
from physics4 import prepare_mesh,static_inputs,plan,initial_peak,current,material_sequence,frame_inputs,integrate
from transformer4 import decode
from observer7 import features,BASE,DATES,START,END

@dataclass(frozen=True)
class Policy:
    alpha:float=.95
    beta:float=1.
    stiffness:float=.65
    failure:float=.35
    missed:float=.55
    cut:float=.75


class World:
    """Control paths differ only at the packet interface and its persistent constitutive readout."""
    def __init__(self,m,net,observer,prefix,drive,path,policy=Policy(),capture=False):
        if path not in ("OPEN","K","N","I","M","LAST","KONLY","RISK","RESET"):
            raise ValueError(path)
        check_view(prefix,drive,START)
        self.m=prepare_mesh(m)
        self.net,self.observer,self.path,self.cfg=net,observer,path,policy
        self.use_material=path in ("M","I","LAST","KONLY","RISK","RESET")
        self.capture=capture
        self.frame=32
        self.received=0
        self.c=plan(m,drive)
        self.base,self.v=static_inputs(m,self.c,prefix,START)
        self.peak=initial_peak(m,prefix,self.v)
        self.x=prefix["x"][:,-1].contiguous()
        self.old,self.older=self.x,prefix["x"][:,-2]
        self.first=prefix["first"].clone()
        self.initial=self.first>START
        self.live=self.initial
        self.start_first=self.first.clone()
        self.damage=prefix["damage"][:,-1].float()
        self.hazard=torch.zeros_like(self.damage)
        self.window=initial_history(m,self.c,prefix,32)
        self.context=net.encode_prefix(material_sequence(m,prefix,START))
        self.last=self.x
        self.when=torch.full_like(self.x[...,0],32)
        self.posterior=self.x.new_tensor(BASE).view(1,1,5).expand(len(self.x),m.e,5)
        self.valid=torch.zeros_like(self.live)
        self.hidden=None
        self.evidence=torch.zeros_like(self.first)
        self.cause=torch.zeros_like(self.first)
        self.residual=self.x.new_zeros(3)
        self.faults=torch.zeros(9,device=self.x.device,dtype=torch.long)
        self.trace=[]
        self.logs=[]
        self.history={}
        self.remember()

    def remember(self):
        self.history[self.frame]=(self.x,self.v)

    def observe(self,packet):
        f=packet.frame
        if self.frame!=f or self.received>=f or self.path=="OPEN" or (self.path=="LAST" and f!=48):
            raise ValueError("Measurements are admissible exactly once and only at the current frame")
        m=self.m
        packet.check(m,f,len(self.x))
        before_x,before_v=self.x,self.v
        live=self.first>f*4
        a=None
        if self.path!="K" or self.capture:
            a=features(m,self.c,self.x,self.v,self.first,self.peak,self.hazard,packet,self.last,self.when)
        if self.capture:
            self.trace.append((a,before_x,before_v))
        seen=packet.seen
        if self.path=="K":
            err=torch.where(seen[...,None],packet.xy-self.x,0.)
            dx=self.cfg.alpha*err
            dv=(self.cfg.beta/.48)*err
        else:
            dx,dv,h=self.observer.motion(m,a)
        self.x=self.x+dx
        self.v=self.v+dv
        self.faults[5]+=((~seen)&((self.x!=before_x)|(self.v!=before_v)).any(-1)).sum()
        direct=packet.broken&live
        missed=torch.zeros_like(live)
        if self.use_material:
            keep=self.path!="I"
            prev=None if self.path=="RESET" else self.hidden
            memory,post,_=self.observer.material(m,a,h,prev,keep)
            touch=a["touch"]
            old=self.posterior
            # A currently confirmed survivor is not an undetected break.
            q=torch.where(packet.known,packet.broken.float(),post[...,4])
            post=torch.cat((post[...,:4],q[...,None]),-1)
            self.posterior=torch.where(touch[...,None],post,old)
            self.valid=self.valid|touch
            self.evidence=self.evidence+touch.to(self.evidence.dtype)
            self.hidden=memory if self.hidden is None else torch.where(touch[...,None],memory,self.hidden)
            self.faults[6]+=((~touch)&(old!=self.posterior).any(-1)).sum()
            if self.path!="KONLY":
                missed=touch&~packet.known&(q>=self.cfg.cut)
        cut=direct|missed
        self.faults[7]+=(cut&~live).sum()
        conflict=packet.known&~packet.broken&~live
        self.first=torch.where(cut,4*f,self.first)
        self.cause=torch.where(direct,2,torch.where(missed,3,self.cause))
        self.damage=torch.where(cut,1.,self.damage)
        self.last=torch.where(seen[...,None],packet.xy,self.last)
        self.when=torch.where(seen,float(f),self.when)
        self.received=f
        self.remember()
        # Observation impulses are reported separately from the mechanical balance.
        kinetic=.5*(self.v.square()-before_v.square()).sum(-1).mean(1)
        jump=dx.norm(dim=-1).mean(1)
        vel=dv.norm(dim=-1).mean(1)
        fields=[seen.sum(1),packet.known.sum(1),packet.broken.sum(1),direct.sum(1),missed.sum(1),
                conflict.sum(1),jump,vel,kinetic,kinetic.abs(),self.valid.sum(1)]
        self.logs.append((f,torch.stack(fields,1),before_x,before_v,self.x,self.v,
                          self.posterior,self.valid,self.evidence,self.first))

    def law(self,raw,stretch):
        k,risk,inc=decode(raw,stretch,self.peak,"C")
        if not self.use_material or not self.received:
            return k,risk,inc
        mu_k,mu_c,sd_k,sd_c,miss=self.posterior.unbind(-1)
        valid=self.valid.float()
        if self.path!="RISK":
            # Bounded precision weighting of the bond posterior and the original network.
            weight=valid*self.cfg.stiffness*(.32/sd_k).clamp(.5,1.25)
            k=torch.lerp(k,mu_k,weight.clamp_max(1.))
        if self.path!="KONLY":
            # Remaining uncertainty that an apparently intact bond has already failed.
            # Confirmed cuts have no load path. Keep their constitutive stiffness positive.
            attenuate=torch.where(self.first>END,valid*miss,0.)
            k=k*(1.-self.cfg.missed*attenuate)
            width=sd_c*(3.**.5/3.141592653589793)
            dh=(F.softplus((stretch-mu_c)/width)-F.softplus((self.peak-mu_c)/width)).clamp_min(0.)+1.e-9
            w=valid*self.cfg.failure*(.012/sd_c).clamp(.5,1.25)
            risk=torch.lerp(risk,dh,w.clamp_max(1.))
            inc=torch.lerp(inc,.075*(stretch-.55*mu_c).clamp_min(0.),w.clamp_max(1.))
        return k,risk,inc

    def advance(self,stop,inspect=False):
        if not self.frame<stop<=64:
            raise ValueError("Time must move forward")
        m=self.m
        details=[]
        for f in range(self.frame,stop):
            if f!=32:
                token=frame_inputs(m,self.c,self.x,self.old,self.older,self.first>4*f,f)
                self.window=torch.cat((self.window[:,1:],token[:,None]),1)
                self.older,self.old=self.old,self.x
            sim=(m.time_axis[None]+f-15>32).expand(len(self.x),-1)
            time=self.net.encode_frame(self.window,sim)
            for k in range(4*f,4*f+4):
                live=self.first>k
                x,v=self.x,self.v
                st,unit=m.geometry(x)
                nodes,edges=current(m,self.c,x,v,k,st,unit,live,self.peak)
                raw=self.net.transition(m,time,self.context,self.base,nodes,edges,live,m.pieces(live))
                stiff,dh,inc=self.law(raw,st)
                self.x,self.v,force,ext,pair=integrate(m,self.c,x,v,k,st,unit,stiff,live)
                self.residual=torch.maximum(self.residual,balance(x,v,force,ext,self.v))
                self.faults[0]+=((~live)&pair.ne(0).any(-1)).sum()
                self.faults[1]+=(~self.live&live).sum()
                self.faults[2]+=((self.first!=self.start_first)&~self.initial).sum()
                self.hazard=self.hazard+dh*self.initial
                self.peak=torch.maximum(self.peak,st)
                cut=live&((self.hazard>=1.)|(self.damage+inc>=1.))
                self.first=torch.where(cut,k+1,self.first)
                self.cause=torch.where(cut,1,self.cause)
                new=torch.where(self.first<=k+1,1.,(self.damage+inc).clamp_max(1.))
                self.faults[3]+=(new<self.damage).sum()
                self.faults[4]+=((self.first<=k+1)&(new!=1.)).sum()
                self.faults[8]+=(stiff<=0).sum()
                self.damage=new
                self.live=live
                if inspect:
                    details.append((stiff,dh,force,pair,live,self.x,self.v,self.hazard))
            self.frame=f+1
            self.remember()
        return details

    def output(self):
        x,v=[torch.stack(z,1) for z in zip(*self.history.values())]
        finite=all(bool(torch.isfinite(t).all()) for t in (x,v,self.hazard,self.damage,self.posterior,self.residual))
        if not finite or self.faults.any() or float(self.residual.max())>32*torch.finfo(torch.float32).eps:
            raise RuntimeError(("Unsafe trajectory",finite,self.faults.tolist(),self.residual.tolist()))
        return dict(x=x,v=v,first=self.first,cause=self.cause,cum=self.hazard,residual=self.residual,
                    violations=self.faults,finite=finite,logs=self.logs,trace=self.trace)


@torch.no_grad()
def predict(m,net,observer,view,packets,path,policy=Policy(),stop=64,capture=False):
    w=World(m,net,observer,*view,path,policy,capture)
    for p in packets:
        if p.frame>stop:
            raise ValueError("Input includes data beyond the requested end")
        w.advance(p.frame)
        w.observe(p)
    if w.frame<stop:
        w.advance(stop)
    return w.output()
