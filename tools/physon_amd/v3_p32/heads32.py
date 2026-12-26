"""Symmetric constitutive and substep hazard heads. No hidden material inputs."""
import torch
from torch import nn
from torch.nn import functional as F
from core32 import DT,E,N


def plan_view(d):
    return {k:d[k] for k in ("axis","rate","ramp","A")}


def observe(d,at,exact_velocity=False):
    # Only observations at stored frame times are allowed at startup.
    first=d["first"]
    # Replace all not-yet-broken event times by a single sentinel before handing off.
    unavailable=torch.full_like(first,257)
    seen=dict(x=d["x"][:,:at+1:4].contiguous(),damage=d["damage"][:,:at+1:4].contiguous(),
              first=torch.where(first<=at,first,unavailable))
    if exact_velocity:
        seen["v_now"]=d["v"][:,at].contiguous()
    return seen


def init_static(m,c,obs,at):
    """Approximate material evidence from public prefix motion and damage, not true accelerations."""
    x=obs["x"]
    a,b,p=x[:,-1],x[:,-2],x[:,-3]
    s,u=m.geometry(a)
    s1,u1=m.geometry(b)
    d=obs["damage"][:,-1].float()
    past=obs["damage"][:,-2].float()
    alive=obs["first"]>at
    vel=(a-b)/.12
    speed0=vel[:,m.d]-vel[:,m.s]
    open0=(speed0*u).sum(-1)
    acceleration=(a-2*b+p)/(.12**2)
    goal=m.ref+c["eps"][:,at-4,None,None]*c["axis"]
    ref=m.scatter((2*s1*(obs["first"]>at-4))[...,None]*u1)
    residual=acceleration-4*(goal-b)+.95*(a-p)/.24-ref
    projected=((residual[:,m.s]-residual[:,m.d])*u1).sum(-1)
    gain=(d-past).clamp_min(0.)
    # A causal proxy for softening onset. Never consumed as a threshold.
    proxy=(.625*s1+.375*s-gain/.3)/.55
    proxy=torch.where(gain>1.e-6,(proxy-.072)*60.,0.)
    disp=c["axis"][:,m.d]-c["axis"][:,m.s]
    load_proj=(disp*m.dir0).sum(-1)/m.rest
    base=torch.stack((s*20.,open0*30.,d*100.,gain*300.,proxy, (gain>1.e-6).float(),
                   projected*8.,m.rest[None].expand_as(s)*.5,load_proj,
                   (m.dir0[:,0].square()-m.dir0[:,1].square())[None].expand_as(s),
                   (2*m.dir0[:,0]*m.dir0[:,1])[None].expand_as(s),
                   (s-s1)*200.),-1)
    return base.clamp(-10.,10.),alive,s,vel


def local_support(m,alive):
    return (m.sum_to_nodes(alive.float())/m.degree).clamp(0,1)


def dynamic(m,c,x,v,k,st,u,support):
    rv=v[:,m.d]-v[:,m.s]
    op=(rv*u).sum(-1)/m.rest
    sh=(rv[...,0]*u[...,1]-rv[...,1]*u[...,0]).abs()/m.rest
    l,r=support[:,m.s],support[:,m.d]
    amp=c["eps"][:,k,None]
    ext=c["clock"][:,k//4]
    return torch.stack((st*20.,op*40.,sh*40.,(2.-l-r)*3.,(l-r).abs()*3.,
                        amp.expand_as(st)*12.,ext[:,None,2].expand_as(st),ext[:,None,5].expand_as(st)),-1).clamp(-10,10)


def hazard_input(dyn,stretch,peak):
    return torch.stack((peak*16.,(stretch-peak)*180.,(stretch-.055)*40.,
                        (dyn[...,1]*stretch)*10.),dim=-1).clamp(-10.,10.)


class Symmetric(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(32,6),nn.Tanh())

    def context(self,m,z):
        h=self.embed(z)
        a,b=h[:,m.s],h[:,m.d]
        return torch.cat((.5*(a+b),(a-b).abs()),-1)


class Elastic(Symmetric):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(32,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,1))

    def forward(self,m,z,base,dyn):
        ctx=self.context(m,z)
        y=self.net(torch.cat((base,dyn,ctx.to(base.dtype)),-1)).squeeze(-1).float()
        return 1.1+1.8*torch.sigmoid(y)


class Hazard(Symmetric):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(36,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,2))

    def read(self,ctx,base,dyn,extra):
        return self.net(torch.cat((base,dyn,extra,ctx.to(base.dtype)),-1)).float()

    def forward(self,m,z,base,dyn,extra):
        return self.read(self.context(m,z),base,dyn,extra)


def convert(raw,stretch,peak):
    # Bursts occur on outward record crossings. Hazard is measured per unit of positive excursion.
    ds=(stretch-peak).clamp_min(0.)
    integrated=F.softplus(raw[...,0]-2.)*(ds*100.)+1.e-9
    damage=DT*.025*F.softplus(raw[...,1]-1.)
    return integrated,damage


def event_loss(raw,st,peak,label,dd,active):
    dh,inc=convert(raw,st,peak)
    ll=torch.where(label,-torch.log(-torch.expm1(-dh)),dh)
    damage=F.smooth_l1_loss(inc*3000,dd*3000,reduction="none",beta=.15)
    damage=damage*(~label)
    denom=active.float().sum().clamp_min(1.)
    bce=(ll*active).sum()/denom
    aux=(damage*active).sum()/denom
    return bce*200.+.20*aux,bce.detach(),aux.detach()


def key_subset(raw,st,peak,active):
    # Fixed quota of one fifth of all candidates. Active keys outrank inactive padding.
    # A plateau may have zero instantaneous increments, so include proximity as a secondary cue.
    dh,_=convert(raw,st,peak)
    scores=dh+1.e-5*st.clamp(-1.,1.)
    return torch.topk(scores.masked_fill(~active,-100.),E//5,dim=1,sorted=False).indices


class EdgeRefiner(nn.Module):
    """One query per selected undirected edge. Attend to both live endpoint neighborhoods."""
    def __init__(self):
        super().__init__()
        self.key=nn.Linear(36,32)
        self.val=nn.Linear(36,32)
        self.query=nn.Linear(26,32)
        self.head=nn.Sequential(nn.Linear(58,48),nn.SiLU(),nn.Linear(48,2))

    def forward(self,m,z,base,dyn,extra,raw,active,keys):
        imgs=torch.cat((base,dyn,extra,raw),-1)
        summary=m.sum_to_nodes(torch.stack((dyn[...,0],dyn[...,1],extra[...,0],raw[...,0].clamp(-10.,10.)),-1)
                               *active[...,None])/m.sum_to_nodes(active.float()).clamp_min(1.)[...,None]
        nodes=torch.cat((z,summary),-1)
        b=torch.arange(len(z),device=z.device)[:,None]
        u,v=m.s[keys],m.d[keys]
        sel=imgs[b,keys]
        q=self.query(sel)
        k=self.key(nodes)
        w=((k[b,u]-k[b,v])*q).sum(-1)
        w=torch.sigmoid(w.float()*(32**-.5))[...,None]
        val=self.val(nodes)
        feature=w*val[b,u]+(1-w)*val[b,v]
        return raw[b,keys]+self.head(torch.cat((sel,feature),-1)).float()
