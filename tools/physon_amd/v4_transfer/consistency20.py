"""Cross-check the frozen posterior against the same three nondestructive sensor responses.
A small-displacement tangent and its adjoint are diagnostics, never the time-stepping engine.
"""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal
from interior19 import Exchange,location
from probe16 import MAG,PULSE


def operators(m,p,base,mu):
    # The projectile has no contact in any low-amplitude probe.
    device=m.device
    active=m.b<m.bound
    a,b=m.a[active],m.b[active]
    rest=m.rest[active]
    direction=(m.ref[b]-m.ref[a])/rest[:,None]
    frac=p["shell"].float().clone()
    frac[:,m.core]=mu
    lo,hi=torch.minimum(frac[:,a],frac[:,b]),torch.maximum(frac[:,a],frac[:,b])
    prop=torch.bmm(torch.stack((1.-hi,hi-lo,lo),2),base.encode(p["materials"]))
    # Reference-frame tangent of the frozen material Transformer at rest.
    sample=prop.new_zeros(*prop.shape[:2],4,5)
    sample[...,4]=rest[None,:,None]-1.
    k,_,vis=base.response(prop,sample)
    step=m.ref.new_zeros((m.bound,3,3))
    z=m.ref[:m.bound]
    for j in range(3):
        mask=z[:,j].abs()==z[:,j].abs().max()
        step[:,j,j]=-MAG*mask.float()*z[:,j].sign()
        step[:,j,(j+1)%3]=step[:,j,j]*z[:,(j+2)%3]*.29
    assert torch.equal(m.a[m.edges],a[m.edges]) and torch.equal(m.b[m.edges],b[m.edges])
    return a,b,direction,k/rest[None],vis,step


def forward_terms(ops,absent,ids,keep=True):
    # N sites x three independent probe loads x three spatial components.
    a,b,unit,k,vis,speed=ops
    support=torch.ones_like(k)
    support[:,ids]=1.-absent
    v=speed[None].expand(len(k),-1,-1,-1)
    u=torch.zeros_like(v)
    tape=[]
    history=[]
    for t in range(96):
        du=((u[:,b]-u[:,a])*unit[None,:,None]).sum(-1)
        dv=((v[:,b]-v[:,a])*unit[None,:,None]).sum(-1)
        raw=k[:,:,None]*du+vis[:,:,None]*dv
        if keep:
            history.append(raw[:,ids].contiguous())
        pair=(raw*support[...,None])[...,None]*unit[None,:,None]
        f=torch.zeros_like(u)
        f.index_add_(1,a,pair)
        f.index_add_(1,b,-pair)
        v=v+(.01/1.18)*f
        u=u+.01*v
        if t+1 in PULSE:
            tape.append(u)
    return torch.stack(tape,2),support,history


def adjoint(ops,support,tape,ids,du):
    """VJP per sampling date and probe axis, with respect to uncertain initial edge presence."""
    a,b,unit,k,vis,_=ops
    # B, N, dates, loading direction, xyz
    gx=torch.zeros_like(du)
    gv=torch.zeros_like(du)
    out=du.new_zeros(len(du),len(ids),4,3)
    normal=unit[None,:,None,None]
    k=(support*k)[:,:,None,None,None]
    vis=(support*vis)[:,:,None,None,None]
    for i in range(95,-1,-1):
        if i+1 in PULSE:
            j=PULSE.index(i+1)
            gx[:,:,j]+=du[:,:,j]
        gv=gv+.01*gx
        adj=(.01/1.18)*((gv[:,a]-gv[:,b])*normal).sum(-1)
        out-=adj[:,ids]*tape[i][:,:,None]
        direction=adj[...,None]*normal
        x=direction*k
        v=direction*vis
        gx.index_add_(1,a,-x)
        gx.index_add_(1,b,x)
        gv.index_add_(1,a,-v)
        gv.index_add_(1,b,v)
    return out


def tangent(m,p,net,signal,est):
    """Only the probe signal from the observed object is used. No optimised field is written back."""
    ops=operators(m,p,net,est["material"])
    ref=operators(m,p,net,torch.full_like(est["material"],.5))
    nom,_,_=forward_terms(ref,torch.zeros_like(est["prob"]),m.edges,False)
    pred,weight,history=forward_terms(ops,est["prob"],m.edges)
    delta=signal.transpose(2,3)
    difference=(pred-nom)[:,m.faces]-delta[...,:3]
    observed=delta[...,3:]
    scale=.00085
    residual=difference/scale
    d=observed*residual/(1.+residual.square()).sqrt()/scale
    du=torch.zeros_like(pred)
    du[:,m.faces]=d
    slope=adjoint(ops,weight,history,m.edges,du)
    action=torch.stack(history,2)
    force=torch.stack([action[:,:,t-1] for t in PULSE],2)
    confidence=(observed*residual.abs()).sum(1)/observed.sum(1).clamp_min(1.)
    average=confidence.mean(-1)
    return torch.cat((slope.asinh().clamp(-7.,7.),force*3.,
           average[:,None].expand(-1,len(m.edges),-1,-1)),3)


def token_geometry(m):
    a,b=m.xyz[m.u],m.xyz[m.w]
    d=b-a
    midpoint=.5*(a+b)
    geom=torch.cat((location(midpoint,m.eta),d,d.abs()),1)
    distance=(midpoint[:,None]-midpoint[None]).square().sum(2)
    linked=(m.u[:,None]==m.u[None])|(m.w[:,None]==m.w[None])|(m.u[:,None]==m.w[None])|(m.w[:,None]==m.u[None])
    bias=distance[None]*m.ref.new_tensor([-.05,-.35,-.9,-.35])[:,None,None]
    bias[3]=bias[3].masked_fill(~linked,-1.e4)
    return geom,bias


def evidence_tokens(m,p,base,x,z):
    q=tangent(m,p,base,x,z)
    prob=z["prob"].clamp(.0001,.9999)
    mu,sd=z["material"],z["sd"]
    cond=torch.stack((prob,prob.logit().clamp(-7.,7.),mu[:,m.u],mu[:,m.w],sd[:,m.u],sd[:,m.w]),2)
    return q,cond


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=Temporal(9,32,4)
        self.input=nn.Linear(62,32)
        self.first=ExchangeSmall()
        self.second=ExchangeSmall()
        self.final=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,1))

    def forward(self,sequence,context,geometry,mask):
        t=self.time(sequence)
        y=self.input(torch.cat((context,geometry,t.float()),-1))
        y=self.second(self.first(y,mask),mask)
        return context[...,1]+self.final(y).squeeze(-1).float()


class ExchangeSmall(nn.Module):
    def __init__(self):
        super().__init__()
        from transformer4 import Residual
        self.qkv=nn.Linear(32,96)
        self.norm=nn.LayerNorm(32)
        self.out=Residual(32)

    def forward(self,x,mask):
        b,e,_=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,e,3,4,8).permute(2,0,3,1,4).unbind(0)
        values=F.scaled_dot_product_attention(q,k,v,attn_mask=mask.to(q.dtype))
        return self.out(x,values.transpose(1,2).reshape(b,e,32))


def supplemental(m,p,net,x,z,model):
    a,b=evidence_tokens(m,p,net,x,z)
    g,mask=token_geometry(m)
    prob=model(a,b,g[None].expand(len(x),-1,-1),mask[None]).sigmoid()
    available=x[...,3].flatten(1).gt(0.).any(1)[:,None]
    return torch.where(available,prob,z["prob"])
