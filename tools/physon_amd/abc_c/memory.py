"""Matched full Transformer estimators. No reference material, cycle ID or q in forward."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import FullTransformer,Temporal,FULL
from plate import H

ARMS=("current","peak","history","accum","command")
PUBLIC={"live","r","control","soft","fatigue","probe"}


def public(data,idx):
    return {k:v[idx] for k,v in data.items()}


def nominal(q):
    return {"k":torch.full_like(q,4.),"crit":torch.full_like(q,.080),"q":q}


def effective(view,pr):
    k=pr["k"]*(1.-2.*pr["q"]*view["soft"]).clamp_min(.5)
    c=pr["crit"]*(1.-3.*pr["q"]*view["fatigue"]).clamp_min(.5)
    return k,c


def observable(m,x,arm):
    assert set(x)==PUBLIC
    r=x["r"]
    if arm=="current":return r[:,-1:].expand_as(r)
    if arm=="peak":return r.amax(1,keepdim=True).expand_as(r)
    if arm=="command":return x["control"][:,:,None]*m.u0[:,1].square()[None,None]*x["live"][:,None]
    if arm in ("history","accum","rule","variation"):return r
    raise ValueError(arm)


def rule(m,x,name):
    # Strong diagnostic controls. Only measured samples and public scale.
    r=observable(m,x,name).clamp_min(0)
    if name=="rule":
        q=torch.diff(r.pow(3),dim=1,prepend=torch.zeros_like(r[:,:1])).clamp_min(0.).sum(1)/(3*.05**2)
    else:
        variation=torch.diff(r,dim=1,prepend=torch.zeros_like(r[:,:1])).clamp_min(0.).sum(1)
        q=variation*r.amax(1).square()/(3*.05**2)
    return nominal(q)


class PairHistory(nn.Module):
    """Shared causal two-readout attention. Accumulation is monotone by construction."""
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(3,12)
        self.out=nn.Linear(4,1)

    def forward(self,r,add):
        z=r.clamp_min(0.)/.05
        prev=torch.cat([torch.zeros_like(z[:,:1]),z[:,:-1]],1)
        u=torch.stack((z,prev,(z-prev)),3)
        q,k,v=self.qkv(u).chunk(3,-1)
        ko=torch.cat((k[:,:1],k[:,:-1]),1)
        vo=torch.cat((v[:,:1],v[:,:-1]),1)
        weight=((q*(k-ko)).sum(-1,keepdim=True)*.5).sigmoid()
        gate=F.softplus(self.out(weight*v+(1.-weight)*vo).squeeze(-1))
        if add:
            return ((z-prev).clamp_min(0)*gate).sum(1)*.024
        return .05*gate.mean(1)


class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=FullTransformer("C")
        self.net.node_time=Temporal(8,32,H,True)
        self.net.bond_time=Temporal(6,16,H)
        self.local=PairHistory()

    def forward(self,m,x,arm):
        r=observable(m,x,arm)
        batch,steps,edges=r.shape
        live=x["live"]
        sf,ft=x["soft"].float(),x["fatigue"].float()
        sr=sf.expand(-1,edges)
        fr=ft.expand(-1,edges)
        r0=r/.05
        old=torch.cat((torch.zeros_like(r0[:,:1]),r0[:,:-1]),1)
        # Duration is common. No per-history identifier or history-dependent cutoff.
        seq=torch.stack((r0,old,r0-old,r0.square(),sr[:,None].expand_as(r),fr[:,None].expand_as(r)),3)
        mat=self.net.encode_prefix(seq.transpose(1,2),FULL)
        degree=live.float()@m.conn.abs()
        counts=degree[:,None].clamp_min(1.)
        a=r0@m.conn.abs()/counts
        b0=r0@m.conn/counts
        refs=(m.ref/4.)[None,None].expand(batch,steps,-1,-1)
        node_seq=torch.cat((a[...,None],b0[...,None],a.square()[...,None],refs,
                            (degree[:,None,:,None]/8.).expand(-1,steps,-1,-1),
                            sf[:,None,:,None].expand(-1,steps,m.n,1),ft[:,None,:,None].expand(-1,steps,m.n,1)),3)
        flags=torch.zeros(batch,steps,device=r.device,dtype=torch.bool)
        time=self.net.encode_frame(node_seq,flags,FULL)
        g=(m.mids/4.)[None].expand(batch,-1,-1)
        uv=m.u0[None].expand(batch,-1,-1)
        sig=torch.stack((live.float(),sr,fr,m.rest[None].expand_as(sr),r0[:,-1],
                         degree[:,m.s]/8.,degree[:,m.d]/8.,(uv[:,:,1]).abs()),2)
        edge=torch.cat((sig,g,uv),2)
        nodes=node_seq[:,-1]
        out=self.net.transition(m,time,mat,edge,nodes,edge,live,m.graph(live),FULL)
        hist=self.local(r,arm=="accum")
        if arm=="accum":
            qhat=(hist*(1.+.20*out[...,0].tanh())).clamp(0.,.20)
        else:
            qhat=.14*torch.sigmoid(out[...,0]+hist*10.-1.7)
        return nominal(qhat*live)


def objective(m,module,X,Y,arm):
    pr=module(m,X,arm)
    k,c=effective(X,pr)
    # Loss is on retained effective constants, never the hidden integral itself.
    mask=X["live"]
    e=(k/4.-Y["k"]/4.).square()+(c/.08-Y["crit"]/.08).square()
    return (e*mask).sum()/mask.sum().clamp_min(1)*100
