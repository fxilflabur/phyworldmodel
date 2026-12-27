"""Learned missed-fracture risk and instrumented physical forces on the target in 3-D."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal,Residual
from actions19 import setup,finish


def slots(m):
    a,b=m.a.cpu().tolist(),m.b.cpu().tolist()
    adjacency=[[] for _ in range(m.n)]
    for e,(u,v) in enumerate(zip(a,b)):
        adjacency[u].append(e)
        adjacency[v].append(e)
    return torch.as_tensor([r+[-1]*(26-len(r)) for r in adjacency],device=m.device,dtype=torch.long)


def nearest(m,lookup,feat,live,ix):
    # High-tension live neighbors, excluding the querying edge and all dead slots.
    load=feat[...,0].abs()+.12*feat[...,1].abs()+.06*feat[...,8].abs()
    values=load.masked_fill(~live,-10.)[:,lookup].masked_fill(lookup[None]<0,-10.)
    best,rank=values.topk(4,dim=2)
    near=lookup[None].expand(len(live),-1,-1).gather(2,rank)
    batch=torch.arange(len(live),device=m.device)[:,None]
    index=[]
    flags=[]
    for node in (m.a[ix],m.b[ix]):
        edges=near[batch,node]
        use=(best[batch,node]>=0.)&(edges!=ix[...,None])
        rank=(8*use.long()-torch.arange(4,device=m.device)).topk(3,dim=2).indices
        index.append(edges.gather(2,rank))
        flags.append(use.gather(2,rank))
    chosen=torch.cat(index,2)
    mask=torch.cat(flags,2)
    return feat[batch[:,:,None],chosen.clamp_min(0),:16],mask


class Hazard(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=Temporal(24,32,4)
        self.near=nn.Linear(16,32)
        self.norm=nn.LayerNorm(32)
        self.kv=nn.Linear(32,64)
        self.q=nn.Linear(32,32)
        self.post=Residual(32)
        self.out=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,4))

    def forward(self,history,neighbors,mask):
        y=self.time(history)
        b,e,c=y.shape
        pool=torch.cat((y[:,:,None],self.near(neighbors)),2)
        k,v=self.kv(self.norm(pool)).view(b,e,7,2,4,8).unbind(3)
        q=self.q(self.norm(y)).view(b,e,1,4,8)
        score=(k*q).float().sum(-1)*.35355339
        score=torch.cat((score[:,:,:1],score[:,:,1:].masked_fill(~mask[...,None],-1.e6)),2)
        evidence=(score.softmax(2)[...,None]*v.float()).sum(2).flatten(-2)
        return self.out(self.post(y,evidence.to(y.dtype))).float()


class Meter:
    """Read the vector passed to the actual pair-force accumulator, before the cut."""
    def __init__(self,m,world,forecast,est,policy,record=False,sample=None):
        self.base=m
        self.a=m.a
        self.w=world
        self.inner=world.net
        self.predictor=forecast
        self.policy=policy
        self.record=record
        self.sample=sample
        self.steps=[]
        self.log=[]
        self.samples=[]
        self.lookup=slots(m)
        self.rate=None
        self.loss=world.mat[...,0].new_zeros(world.live.shape)
        self.peak=torch.zeros_like(self.loss)
        self.history=None
        self.support=torch.zeros_like(self.loss)
        self.support[:,m.edges]=est["prob"]
        self.spread=world.x.new_zeros(len(world.x),m.n)
        self.spread[:,m.core]=est["sd"]
        self.material=world.x.new_zeros(len(world.x),m.n)
        self.material[:,m.core]=est["material"]
        self.region=(m.b<m.bound)
        self.interior=m.mask[m.a]|m.mask[m.b]
        self.fixed=m.mask[m.a]&m.mask[m.b]
        self.fail_budget=(((1.-self.support)*(~world.live))[:,self.region]).sum(1)
        self.link=torch.arange(m.e,device=m.device)[None].expand(len(world.x),-1)
        self.w.net=self
        self.w.m=self

    def __getattr__(self,k):
        return getattr(self.base,k)

    def scatter(self,q,s,t):
        if s is self.a and self.record:
            force=q.norm(dim=-1)
            loss=torch.where(self.w.live,self.loss,1.)
            self.steps.append((force,loss))
        return self.base.scatter(q,s,t)

    def tokens(self,k,c,v,sequence):
        m,w=self.base,self.w
        st=sequence[:,:,-1,0]*.125
        dv=sequence[:,:,-1,1]
        peak=self.peak
        a,b=m.a,m.b
        mean=.5*(self.material[:,a]+self.material[:,b])
        spread=.5*(self.spread[:,a]+self.spread[:,b])
        age=w.live.float()
        count=m.neighborhood(age,w.live)
        z=sequence[:,:,-1]
        vec=(m.ref[b]-m.ref[a])/m.rest[:,None]
        broad=lambda t:t[None].expand_as(st)
        data=(st*15.,dv,peak*15.,self.support,(k-35.)/16.,(c-.08)*25.,
              (st-c)*36.,(peak-c)*36.,(k*st+v*dv/.8)*.25,
              mean,spread*6.,z[...,2],z[...,3],z[...,4],(2.-count[:,a]-count[:,b])*2.,
              broad(self.fixed.float()),broad(self.interior.float()),broad(self.region.float()),
              broad(vec[:,0]),broad(vec[:,1]),broad(vec[:,2]),torch.full_like(st,w.step/160.),
              (sequence[:,:,-1,0]-sequence[:,:,-4,0])*5.,(w.hit<=w.step).float()[:,None].expand_as(st))
        return torch.stack(data,2).clamp(-6.,6.)

    def update(self,k,c,v,sequence):
        m,w=self.base,self.w
        z=self.tokens(k,c,v,sequence)
        self.history=(z[:,:,None].expand(-1,-1,4,-1).contiguous() if self.history is None else
                      torch.cat((self.history[:,:,1:],z[:,:,None]),2))
        if self.sample is not None:
            g=self.sample
            score=torch.rand(w.live.shape,device=m.device,generator=g)
            enough=w.live&self.region[None]
            rand=score.masked_fill(~enough,-10.).topk(40,dim=1).indices
            edge=(.40*score+2.*self.support+self.fixed.float()[None]+.1*z[...,0].abs())
            edge.masked_fill_(~enough,-10.).scatter_(1,rand,-100.)
            selected=edge.topk(40,dim=1).indices
            high=(z[...,0].abs()*.75+z[...,2].abs()*.25+score*.15).masked_fill(~enough,-10.)
            high.scatter_(1,rand,-100.).scatter_(1,selected,-100.)
            ix=torch.cat((rand,selected,high.topk(48,dim=1).indices),1)
            near,mask=nearest(m,self.lookup,z,w.live,ix)
            batch=torch.arange(len(z),device=m.device)[:,None]
            self.samples.append(dict(history=self.history[batch,ix].half(),near=near.half(),
                                     mask=mask,ix=ix,live=w.live[batch,ix]))
            return
        near,mask=nearest(m,self.lookup,z,w.live,self.link)
        self.rate=self.predictor(self.history,near,mask).sigmoid()

    def response(self,properties,history):
        key,crit,vis=self.inner.response(properties,history)
        st=history[:,:,-1,0]*.125
        step=self.w.step
        if self.sample is not None or self.predictor is not None:
            self.peak=torch.maximum(self.peak,st)
            if step%8==0:
                self.update(key,crit,vis,history)
        if self.predictor is not None:
            ratio,strength,shape,guard=self.policy
            if step%4==0:
                p=self.rate[...,0 if step%8==0 else 1]
                alive=self.w.live&self.region
                level=(key*st+vis*history[:,:,-1,1]/.8).abs()
                risk=p.clamp(1.e-5,1.-1.e-5)
                priority=(risk/(1.-risk))*(.03+level.clamp_max(12.))**shape
                proposal=(strength*priority).clamp_max(.97)*alive
                # Estimated additional lost support, relative to expected incorrect hard gaps at t=0.
                cost=((1.-p)*proposal).sum(1)
                allowed=ratio*self.fail_budget
                alpha=(allowed/cost.clamp_min(1.e-7)).clamp_max(1.)
                self.loss=alpha[:,None]*proposal
                spent=((1.-p)*self.loss).sum(1)
                self.log.append(torch.stack((spent,allowed),1))
            key=key*(1.-self.loss)
            vis=vis*(1.-self.loss)
            # Bounded pre-commit correction. No committed hard connection can change state.
            if guard:
                crit=crit*(1.+guard*(.5-self.rate[...,2])*self.region)
        return key,crit,vis


def run_volume(m,p,est,net,key,predictor=None,policy=None,sample=None,record=True):
    w,actions=setup(m,p,est,net,key)
    meter=Meter(m,w,predictor,est,policy,record,sample)
    try:
        y=finish(w,actions)
        if record:
            assert len(meter.steps)==160
            f,l=zip(*meter.steps)
            y.update(pair=torch.stack(f,1),loss=torch.stack(l,1))
        if meter.log:
            spent=torch.stack(meter.log,1)
            assert (spent[...,0]-spent[...,1]).max()<=1.e-4
            y["budget"]=spent
        if sample is not None:
            y["samples"]=meter.samples
        return y
    finally:
        w.net,w.m=meter.inner,meter.base
        meter.w=None
