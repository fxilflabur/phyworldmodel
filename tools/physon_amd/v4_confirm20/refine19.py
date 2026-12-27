"""Estimate node fractions from the old posterior, real measurement residual, and virtual probe work."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal
from consistency20 import adjoint,forward_terms,operators
from interior19 import Exchange,layout,LIMIT
from grid19 import Brick


def proxy(m,p,net,x,field,gaps,nominal):
    ops=operators(m,p,net,field)
    a,b,unit,k,vis,speed=ops
    ids=torch.arange(len(a),device=m.device)
    miss=vis.new_zeros(vis.shape)
    miss[:,m.edges]=gaps
    pred,coeff,tape=forward_terms(ops,miss,ids)
    delta=x.transpose(2,3)
    raw=pred[:,m.faces]-nominal[:,m.faces]-delta[...,:3]
    residual=raw/.0012
    dy=torch.zeros_like(pred)
    dy[:,m.faces]=delta[...,3:]*residual/(1.+residual.square()).sqrt()/.0012
    # h is the derivative of the robust linearized misfit with respect to edge occupancy.
    h=-adjoint(ops,coeff,tape,ids,dy)*coeff[...,None,None]
    # Approximate sensitivity to node fractions with local slopes of the interpolated pair stiffness.
    code=p["shell"].float().clone()
    code[:,m.core]=field
    u,v=code[:,a],code[:,b]
    stiffness=net.encode(p["materials"])[...,0]
    low=(stiffness[:,2]-stiffness[:,1])[:,None]
    high=(stiffness[:,1]-stiffness[:,0])[:,None]
    norm=(k*m.rest[ids][None]).clamp_min(1.)
    total=h.new_zeros((len(h),m.bound,4,3,5))
    for side,l,r,direction in ((a,u,v,unit),(b,v,u,-unit)):
        slope=torch.where(l==r,.5*(low+high),torch.where(l>r,high,low))/norm
        g=h*slope[...,None,None]
        signed=g[...,None]*direction[None,:,None,None]
        total.index_add_(1,side,torch.cat((g[...,None],g.abs()[...,None],signed),-1))
    z=total[:,m.core].flatten(3).asinh().clamp(-8.,8.)
    agreement=(residual.abs()*delta[...,3:]).sum(1)/(delta[...,3:].sum(1).clamp_min(1.))
    return z,agreement.mean(-1).clamp(0.,10.)


def features(m,p,net,x,z):
    flat=torch.full_like(z["material"],.5)
    nominal=forward_terms(operators(m,p,net,flat),torch.zeros_like(z["prob"]),m.edges,False)[0]
    # Both counterfactuals use only the already acquired images.
    a,u=proxy(m,p,net,x,z["material"],z["uncertain"],nominal)
    b,v=proxy(m,p,net,x,flat,z["uncertain"],nominal)
    info=torch.cat((u,v),-1)[:,None].expand(-1,len(m.core),-1,-1)
    sequence=torch.cat((a,b,info),-1)
    n=len(z["material"])
    counts=flat.new_zeros(n,len(m.core),4)
    for axis in (m.u,m.w):
        counts.index_add_(1,axis,torch.stack((z["prob"],z["uncertain"],z["prob"]*(1.-z["prob"]),
                        torch.ones_like(z["prob"])),2))
    lab=counts[...,:3]/counts[...,3:].clamp_min(1.)
    q=torch.cat((z["material"][...,None],z["sd"][...,None],lab,p["materials"].flatten(1)[:,None].expand(-1,len(m.core),4)),2)
    return sequence,q


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=Temporal(36,48,4)
        self.embed=nn.Linear(48+36+9+18,64)
        self.space=Exchange()
        self.refine=Exchange()
        self.head=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,3))

    def forward(self,x,evidence,positions,mask):
        z=self.embed(torch.cat((self.time(x).float(),x[:,:,-1],evidence,positions),2))
        z=self.space(z,z,mask)
        z=self.refine(z,z,mask)
        pred=self.head(z).float()
        old=evidence[...,0]
        gate=pred[...,2].sigmoid()
        field=torch.lerp(old,pred[...,0].sigmoid(),gate)
        spread=.025+.48*pred[...,1].sigmoid()
        return field,spread,gate


def correct(m,p,net,x,z,head,selection):
    seq,q=features(m,p,net,x,z)
    g=layout(m)
    mu,sd,blend=head(seq,q,g["sites"][None].expand(len(q),-1,-1),g["joint"][None])
    observed=x[...,3].flatten(1).gt(0.).any(1)[:,None]
    alpha,threshold=selection
    material=torch.where(observed,torch.lerp(z["material"],mu,alpha),z["material"])
    scale=torch.where(observed,torch.lerp(z["sd"],sd,alpha),z["sd"])
    # Commit only when initially creating this new hypothesis. No update can revive a hard cut.
    edges=torch.where(observed,z["uncertain"],z["prob"])
    absent=torch.where(observed,edges>=threshold,z["absent"])
    return dict(material=material,sd=scale,prob=edges,absent=absent,uncertain=edges,
                gate=torch.where(observed,blend,torch.zeros_like(blend)))


def options(m,p,old,new):
    return dict(original=old,material=dict(old,material=new["material"],sd=new["sd"]),
                links=dict(old,prob=new["prob"],absent=new["absent"]),joint=new)


def pad(d):
    n=LIMIT[1]-d["field"].size(1)
    assert n>=0
    return dict(d,sequence=F.pad(d["sequence"],(0,0,0,0,0,n)),query=F.pad(d["query"],(0,0,0,n)),
                field=F.pad(d["field"],(0,n)),valid=(torch.arange(LIMIT[1])<d["field"].size(1)).expand(len(d["field"]),-1))


def objective(d,shapes):
    geos=[layout(Brick(s,False,"cuda"),True) for s in shapes[:4]]
    pos,mask=[torch.stack([z[k] for z in geos]) for k in ("sites","joint")]
    def loss(model,ids):
        q=d["query"][ids]
        ix=d["kind"][ids]
        mu,sd,gate=model(d["sequence"][ids],q,pos[ix],mask[ix])
        err=(mu-d["field"][ids])
        # Increase importance for accurate priors so the fallback can stay near identity.
        weight=1.+3.*torch.exp(-6.*(q[...,0]-d["field"][ids]).abs())
        valid=d["valid"][ids].float()
        nll=sd.log()+.5*(err.detach()/sd).square()
        return ((err.square()*weight*6.+.042*nll)*valid).sum()/valid.sum().clamp_min(1.)
    return loss
