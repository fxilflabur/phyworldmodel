"""FT8 reversible hypotheses without healing committed breaks.

Uses the same frozen Transformer modules as HR. An event may suppress support
without deleting a structural edge. All diagnostic sums are per unit mass.
"""
from dataclasses import replace
import torch
from engine7 import World,Policy
from physics4 import frame_inputs,current,integrate
from world4 import balance
from observer7 import START,END

# Added attenuation for suspects, interpolation with the material stiffness estimate.
GRID=((.10,.10),(.22,.10),(.29,.10),(.10,.20),(.22,.20),(.29,.20),(.22,.32),(.29,.32))
WORK=("external","drag","internal","geometry","numerical","release","constitutive",
      "measured_k","measured_u","confirmed","recovered_u","birth","retracted","rejected",
      "direct_retract","pending","initial","final","closure","kin_closure")


class ConfidenceWorld(World):
    def __init__(self,m,net,observer,prefix,drive,kind,policy=Policy(),strength=(.22,.20)):
        assert kind in ("HR","OPEN","HOLD","REVISE","ENERGY")
        self.kind=kind
        self.scale,self.blend=strength
        assert 0<=self.scale<=.29 and 0<=self.blend<=.65 and policy.missed==.7
        self.original=policy
        self.soft=kind not in ("OPEN","HR")
        if self.soft:
            # The learned "missed" head is not sufficient evidence of irreversible failure.
            policy=replace(policy,cut=2.,missed=0.,stiffness=self.blend if kind=="ENERGY" else 0.)
        mode="OPEN" if kind=="OPEN" else "M" if kind=="ENERGY" else "RISK"
        super().__init__(m,net,observer,prefix,drive,mode,policy)
        self.q=torch.zeros_like(self.damage)
        self.pending=torch.zeros_like(self.live)
        self.oldk=None
        self.ledger={name:self.x.new_zeros(len(self.x),dtype=torch.float64) for name in WORK}
        self.crossings=[]
        self.snapshots={}
        self.ek0=self.kin()
        self.anchors={}

    def kin(self):
        return .5*self.v.square().sum(-1).double().mean(1)

    def energy(self,st,stiff,mask):
        return (.5*stiff*st.square()*self.m.rest*mask).double().sum(1)/self.m.n

    def attenuation(self):
        p=self.q
        shortage=self.original.missed*p
        if self.soft:
            shortage=shortage+self.scale*((p-.60)/.40).clamp(0.,1.)
        return shortage

    def law(self,raw,st):
        k,risk,inc=super().law(raw,st)
        if self.soft and self.received:
            k=k*torch.where(self.first>END,1.-self.attenuation(),1.)
        return k,risk,inc

    def observe(self,packet):
        m=self.m
        should=self.pending.clone()
        before=self.first>END
        old_ev=self.evidence
        pre=self.kin()
        kprev=self.oldk
        st0=m.geometry(self.x)[0]
        super().observe(packet)
        st=m.geometry(self.x)[0]
        live=self.first>END
        changed=(self.evidence>old_ev)&live
        self.ledger["measured_k"]+=self.kin()-pre
        self.ledger["measured_u"]+=self.energy(st,kprev,before)-self.energy(st0,kprev,before)
        self.ledger["confirmed"]+=self.energy(st,kprev,before&~live)
        previous=self.attenuation()
        p=self.posterior[...,4]
        if self.kind=="HOLD":
            p=torch.where(should,torch.maximum(self.q,p),p)
        self.q=torch.where(changed,p,self.q)
        self.pending=(self.q>=self.original.cut)&live if self.soft else torch.zeros_like(live)
        restored=should&~self.pending&live
        predicted=self.pending&~should
        self.ledger["birth"]+=predicted.sum(1)
        self.ledger["retracted"]+=restored.sum(1)
        self.ledger["direct_retract"]+=(restored&packet.known&~packet.broken).sum(1)
        self.ledger["rejected"]+=(packet.known&~packet.broken&~before).sum(1)
        self.ledger["pending"]=self.pending.sum(1).double()
        self.crossings.append((packet.frame,predicted,restored))
        if self.soft:
            dk=kprev*(previous-self.attenuation()).clamp_min(0.)/(1.-previous).clamp_min(.01)
            self.ledger["recovered_u"]+=self.energy(st,dk,restored)
        if (restored&(~changed|~before)).any() or (self.pending&~live).any():
            raise RuntimeError("attempted to restore an irrevocable cut or use unobserved evidence")
        self.anchors[packet.frame]=(self.q.clone(),self.pending.clone(),self.first.clone())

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
                self.pending=self.pending&~cut
                self.account(k,st,stiff,x,v,force,ext,live,cut)
                if inspect:
                    details.append((stiff,dh,force,pair,live,self.x,self.v,self.hazard))
            self.frame=f+1
            self.remember()
        return details

    def account(self,k,st,stiff,x,v,force,ext,live,cut):
        z=self.ledger
        w=.5*(self.v+v)
        def work(dv):
            return (w*dv).sum(-1).double().mean(1)
        drive=ext+.6*v
        z["external"]+=work(.03*drive)
        z["drag"]+=work(-.03*.6*v-.35*.03*(v+.03*(force+ext)))
        z["internal"]+=work(.03*force)
        post=self.m.geometry(self.x)[0]
        start=self.energy(st,stiff,live)
        end=self.energy(post,stiff,live)
        z["geometry"]+=end-start
        z["release"]+=self.energy(post,stiff,cut)
        if self.oldk is None:
            z["initial"]=self.ek0+start
        else:
            z["constitutive"]+=start-self.energy(st,self.oldk,live)
        self.oldk=stiff
        if k in (192,255):
            loss=self.attenuation()
            self.snapshots[k]=(torch.where(live,loss,1.),(st*stiff*live).abs(),live)

    def output(self):
        y=super().output()
        z=self.ledger
        kin=self.kin()
        final=self.energy(self.m.geometry(self.x)[0],self.oldk,self.first>self.frame*4)
        z["final"]=kin+final
        z["numerical"]=z["geometry"]+z["internal"]
        z["kin_closure"]=kin-self.ek0-z["external"]-z["drag"]-z["measured_k"]-z["internal"]
        z["closure"]=z["final"]-z["initial"]-z["external"]-z["drag"]-z["measured_k"]-z["measured_u"]-z["numerical"]-z["constitutive"]+z["release"]+z["confirmed"]
        values=torch.stack([z[k] for k in WORK],1)
        if not values.isfinite().all() or values[:,-2:].abs().max()>2.e-6:
            raise RuntimeError(("invalid discrete work balance",values[:,-2:].abs().max().item()))
        y.update(work=values,transitions=self.crossings,support=self.snapshots,anchors=self.anchors)
        return y


@torch.no_grad()
def rollout(m,net,entry,view,series,kind,strength=(.22,.20),stop=64):
    w=ConfidenceWorld(m,net,entry[0],*view,kind,entry[2],strength)
    for packet in series:
        w.advance(packet.frame)
        w.observe(packet)
    if w.frame<stop:
        w.advance(stop)
    return w.output()
