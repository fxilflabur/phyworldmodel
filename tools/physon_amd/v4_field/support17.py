"""Calibrated missed-bond inference with matched active-edge material attention controls."""
import torch
from torch import nn
import torch.nn.functional as F
from transformer4 import Temporal,Residual
from memory11 import Autonomous,CLOCK
from revision8 import RevisedWorld
from state8 import ConfidenceWorld

MODES=("self","bias","kv","blind")


class EdgeEvidence(nn.Module):
    """Same parameterization and optimization budget. Only the material channel placement changes."""
    def __init__(self,mode="kv"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode=mode
        self.local=Temporal(20,24,4)
        self.measure=Temporal(12,24,4)
        self.mix=nn.Linear(48,24)
        self.kine=nn.Linear(7,24)
        self.attr=nn.Linear(7,24,bias=False)
        self.score=nn.Linear(7,3,bias=False)
        self.norm=nn.LayerNorm(24)
        self.q=nn.Linear(24,24)
        self.kv=nn.Linear(24,48)
        self.post=Residual(24)
        self.out=nn.Sequential(nn.LayerNorm(24),nn.Linear(24,2))

    def forward(self,history,measure,neighbors,mask):
        # history B,E,4,20. Replace material fields before a masked-evidence comparison.
        if self.mode=="blind":
            history=torch.cat((history[...,:6],torch.zeros_like(history[...,6:14]),history[...,14:]),-1)
            measure=torch.cat((measure[...,:6],torch.zeros_like(measure[...,6:])), -1)
        t=self.local(history)
        p=self.measure(measure)
        query=self.mix(torch.cat((t,p),-1))
        kin,prop=neighbors[...,:7],neighbors[...,7:]
        if self.mode in ("self","blind"):
            prop=torch.zeros_like(prop)
        val=self.kine(kin)+self.attr(prop if self.mode=="kv" else torch.zeros_like(prop))
        tokens=torch.cat((query[:,:,None],val),2)
        q=self.q(self.norm(query)).view(*query.shape[:2],1,3,8)
        k,v=self.kv(self.norm(tokens)).view(*tokens.shape[:3],2,3,8).unbind(-3)
        z=(q*k).float().sum(-1)*.35355339
        bias=self.score(prop if self.mode=="bias" else torch.zeros_like(prop)).float()
        attention=torch.cat((z[:,:,:1],(z[:,:,1:]+bias).masked_fill(~mask[...,None],-1e6)),2)
        update=(attention.softmax(2)[...,None]*v.float()).sum(2).flatten(2)
        return self.out(self.post(query,update.to(query.dtype))).float()


def reading(m,packet,world,before,velocity):
    st,u=m.geometry(world.x)
    d=world.x-before
    v=world.v-velocity
    a,b=m.s,m.d
    seen=packet.seen
    def dr(x):
        return ((x[:,b]-x[:,a])*u).sum(-1)/m.rest
    mk,mc,sk,sc,q=world.posterior.unbind(-1)
    return torch.stack((st*16.,dr(d)*130.,dr(v)*55.,(seen[:,a]&seen[:,b]).float(),
                        (seen[:,a]|seen[:,b]).float(),packet.known.float(),
                        (mk-2.)/.45,(mc-.072)/.02,sk/.35,sc/.015,q,world.q),-1).clamp(-7.,7.)


def incident(m,z,live):
    # Take three high-load live edges at each endpoint, excluding the query itself.
    load=z[...,0].abs()+.015*z[...,2].abs()
    proxy=load[:,m.safe_inc].masked_fill(~(live[:,m.safe_inc]&m.slot_ok[None]),-100.)
    top,rank=proxy.topk(4,dim=2)
    near=m.safe_inc[None].expand(len(live),-1,-1).gather(2,rank)
    return near,top>=0


def gather(m,z,live,near,ok,ix):
    # All indices belong to the same batch row. No global token connects a cut edge.
    b=torch.arange(len(z),device=z.device)[:,None]
    def get(endpoint):
        node=endpoint[ix]
        e=near[b,node]
        flag=ok[b,node]&(e!=ix[...,None])
        # Select first three after exclusion.
        rank=(flag.long()*8-torch.arange(4,device=z.device)).topk(3,dim=-1).indices
        return e.gather(2,rank),flag.gather(2,rank)
    pa,ma=get(m.s)
    pb,mb=get(m.d)
    index=torch.cat((pa,pb),-1)
    valid=torch.cat((ma,mb),-1)
    features=torch.stack([z[...,k] for k in (0,1,2,4,5,16,19,6,7,8,9,10,11,14)],-1)
    v=features[b[:,:,None],index]
    return v,valid


def event_grid():
    # slope of log force, relative soft-support allowance, blend, survival-hazard response.
    return [(s,b,w,r) for s in (1.,2.) for b in (.65,1.,1.30)
            for w,r in ((.60,0.),(.95,0.),(.90,.55))]


def apportion(prob,force,history,live,setting):
    slope,budget,blend,_=setting
    # Expected healthy support spent by the baseline on the current graph.
    # Bisection enforces the predicted, not oracle, budget per specimen and date.
    p=prob.clamp(.0001,.9999)
    value=torch.logit(p)+slope*(force/.105).clamp(.01,5.).log()
    cost=(1.-p)*live
    cap=(history*cost).sum(1,keepdim=True)*budget
    left=torch.full_like(cap,-12.)
    right=torch.full_like(cap,14.)
    for _ in range(16):
        level=.5*(left+right)
        loss=.99*((value-level)/.20).sigmoid()
        over=(loss*cost).sum(1,keepdim=True)>cap
        left=torch.where(over,level,left)
        right=torch.where(over,right,level)
    proposal=.99*((value-right)/.20).sigmoid()
    target=torch.lerp(history,proposal,blend)
    spent=(target*cost).sum(1)
    return target,spent,cap[:,0],((1.-blend)*history*cost).sum(1)+blend*cap[:,0]


class BudgetWorld(Autonomous):
    """Only soft evidence can be reallocated. Every committed cut remains irreversible."""
    def __init__(self,m,base,entry,view,net=None,setting=None,index=None,swapped=False):
        super().__init__(m,base,entry,view,None,None)
        self.net17=net
        self.setting17=setting
        self.swapped=swapped
        self.select=index
        self.tape=[]
        self.prob=None
        self.diagnostics=[]

    def observe(self,p):
        x,v=self.x,self.v
        super().observe(p)
        self.tape.append(reading(self.m,p,self,x,v))

    def update(self,strain):
        z=self.state_features(strain)
        if self.memory is None:
            self.memory=z[:,:,None].expand(-1,-1,4,-1)
            self.measures=torch.stack(self.tape,2)
        else:
            self.memory=torch.cat((self.memory[:,:,1:],z[:,:,None]),2)
        alive=self.first>256
        m=self.m
        near,ok=incident(m,z,alive)
        if self.select is not None:
            ix=self.select
            bs=torch.arange(len(z),device=z.device)[:,None]
            nbr,mask=gather(m,z,alive,near,ok,ix)
            self.samples.append((self.memory[bs,ix].half(),self.measures[bs,ix].half(),
                                 nbr.half(),mask,alive[bs,ix]))
            return
        preds=[]
        for start in range(0,len(z),8):
            sl=slice(start,start+8)
            idx=torch.arange(m.e,device=z.device)[None].expand(len(z[sl]),-1)
            nbr,mask=gather(m,z[sl],alive[sl],near[sl],ok[sl],idx)
            obs=self.measures[sl]
            h=self.memory[sl]
            if self.swapped:
                obs=torch.cat((obs[...,:6],obs[...,6:].roll(1,0)), -1)
                h=torch.cat((h[...,:6],h[...,6:14].roll(1,0),h[...,14:]),-1)
                nbr=torch.cat((nbr[...,:7],nbr[...,7:].roll(1,0)),-1)
            preds.append(self.net17(h,obs,nbr,mask))
        pred=torch.cat(preds)
        p=pred[...,0].sigmoid()
        self.prob=p
        prior=RevisedWorld.attenuation(self)
        level=strain.abs()*self.posterior[...,0]
        loss,spent,cap,limit=apportion(p,level,prior,alive,self.setting17)
        self.effective=loss
        self.diagnostics.append(torch.stack((spent,cap,limit,(loss*alive).sum(1),(p*alive).sum(1)),-1))

    def law(self,raw,st):
        k,dh,inc=super().law(raw,st)
        if self.prob is not None and self.setting17[-1]>0.:
            # A cautious adjustment before a new hazard commit, never after it.
            factor=1.-self.setting17[-1]*(1.-self.prob).square()
            dh,inc=dh*factor,inc*factor
        return k,dh,inc


class Trace:
    """Physics-only records. Hidden test labels are consumed later by an independent scorer."""
    def account(self,k,st,stiff,x,v,force,ext,live,cut):
        super().account(k,st,stiff,x,v,force,ext,live,cut)
        if k>=192:
            self.record.append(((st*stiff*live).abs(),torch.where(live,self.attenuation(),1.)))

    def output(self):
        out=super().output()
        if self.record:
            out["post_force"]=torch.stack([v for v,w in self.record],1)
            out["post_loss"]=torch.stack([w for v,w in self.record],1)
        return out


class BudgetTrace(Trace,BudgetWorld):
    pass


class OriginalTrace(Trace,RevisedWorld):
    pass


class LegacyTrace(Trace,ConfidenceWorld):
    pass


@torch.no_grad()
def run17(m,base,entry,view,seq,arm,model=None,settings=None):
    if tuple(p.frame for p in seq)!=(36,40,44,48):
        raise ValueError("Unexpected packet time")
    if arm=="HR":
        w=LegacyTrace(m,base,entry[0],*view,"HR",entry[2],(.29,.32))
    elif arm=="LATCH":
        w=OriginalTrace(m,base,entry,view,(1.,.24),True)
    elif arm in ("dense","force"):
        if arm=="dense":
            world=Autonomous
            params=(model,(.0,.45,.15,.0))
        else:
            from adjust14 import LoadAware
            world=LoadAware
            params=(model,(.65,2.,.6))
        cls=type("FrozenTrace",(Trace,world),{})
        w=cls(m,base,entry,view,*params)
    else:
        if model is None or settings is None:
            raise ValueError("Missing support Transformer")
        w=BudgetTrace(m,base,entry,view,model,settings,swapped=arm=="swapped")
    w.record=[]
    for p in seq:
        w.advance(p.frame)
        w.observe(p)
    w.advance(64)
    out=w.output()
    if isinstance(w,BudgetWorld):
        out["budget"]=torch.stack(w.diagnostics,1)
        if (out["budget"][...,0]-out["budget"][...,2]).max()>1.e-3:
            raise RuntimeError("Exceeded estimated support allowance")
    return out

@torch.no_grad()
def prepare(j,g,seed):
    from origin17 import prior2,build,prior_view,packets
    m,base,entries=build(seed)
    d=prior2(g,j*64)
    view=prior_view(d)
    track=[]
    rng=torch.Generator(device=d["x"].device).manual_seed(1700100+j+(100 if g=="dev" else 0))
    for xb in (False,True):
        # Uniform edge samples keep the probability supervision calibrated.
        indices=torch.rand((64,m.e),device=d["x"].device,generator=rng).topk(512,dim=1).indices
        future=d["first"].gather(1,indices)
        w=BudgetWorld(m,base,entries["HR"],view,index=indices)
        for p in packets(m,d,xb):
            w.advance(p.frame)
            w.observe(p)
        w.advance(64)
        y=w.output()
        assert not y["violations"].any() and len(w.samples)==len(CLOCK)
        for t,(a,b,c,mask,live) in zip(CLOCK,w.samples):
            # Training labels measure occupancy over this eight-substep window and by the final step.
            frac=((4*t+8-future).float()/8.).clamp(0.,1.)
            event=(future<=255).float()
            track.append(dict(local=a,readings=b,neighbors=c,mask=mask,live=live,
                              target=torch.stack((frac,event),-1)))
        del w,y
    return {k:torch.cat([t[k] for t in track]) for k in track[0]},dict(inputs=64,records=1024,
                       conditions=2,edges_per_condition=512,dates=CLOCK,shape="bonds")
