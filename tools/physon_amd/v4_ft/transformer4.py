"""All learned state transformations use Transformer blocks.

Time tokens (one stream per particle and one per observed bond), masked
coarse self-attention, a graph Transformer over particles and an undirected
bond decoder. No legacy encoder, recurrent update, Tiny head or learned force
correction is called by this network.
"""
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F

from physics4 import NODE_FRAME,EDGE_FRAME,LAGS,MEMORY

W=32
HEADS=4
MAT=16
DIMS=8


@dataclass(frozen=True)
class Access:
    node_time: bool=True
    bond_time: bool=True
    region: bool=True
    neighbors: bool=True


FULL=Access()
CUTS={"full":FULL,"current":Access(False,False),"no_node_time":Access(node_time=False),
      "no_bond_time":Access(bond_time=False),"isolated":Access(region=False,neighbors=False),
      "no_region":Access(region=False),"no_neighbors":Access(neighbors=False)}


class Residual(nn.Module):
    """Attention projection with residual and an independent pre-norm FFN."""
    def __init__(self,width):
        super().__init__()
        self.out=nn.Linear(width,width)
        self.norm=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,width*2),nn.GELU(approximate="tanh"),nn.Linear(width*2,width))

    def forward(self,token,context):
        hidden=token+self.out(context)
        return hidden+self.ff(self.norm(hidden))


class Temporal(nn.Module):
    """Evaluate the last row of a causal multi-head self-attention block.

    All K,V positions are at or before the query. The unused earlier query
    rows of this single layer never feed the last row, so we do not build them.
    """
    def __init__(self,features,width,steps,flags=False):
        super().__init__()
        self.input=nn.Linear(features,width)
        self.position=nn.Parameter(torch.randn(steps,width)*.08)
        self.simulated=nn.Parameter(torch.randn(width)*.05) if flags else None
        self.norm=nn.LayerNorm(width)
        self.q=nn.Linear(width,width)
        self.kv=nn.Linear(width,2*width)
        self.heads=width//DIMS
        self.post=Residual(width)

    def forward(self,values,predicted=None,enabled=True):
        # B x independent entity x history length x observed features
        n=values.shape[-2]
        if not enabled:
            values=values[:,:,-1:].expand_as(values)
            if predicted is not None:
                predicted=predicted[:,-1:].expand_as(predicted)
        vec=self.input(values)
        vec=vec+self.position.to(vec.dtype)
        if self.simulated is not None:
            vec=vec+predicted[:,None,:,None].to(vec.dtype)*self.simulated.to(vec.dtype)
        a=self.norm(vec)
        shape=a.shape[:2]
        q=self.q(a[:,:,-1]).reshape(*shape,1,self.heads,DIMS)
        kv=self.kv(a).reshape(*shape,n,2,self.heads,DIMS)
        scores=(q*kv[:,:,:,0]).float().sum(-1)*(DIMS**-.5)
        weights=scores.softmax(2).to(kv.dtype)
        v=(weights[...,None]*kv[:,:,:,1]).sum(2)
        return self.post(vec[:,:,-1],v.flatten(2))


class FragmentAttention(nn.Module):
    """Dense attention only within the current surviving part of each 4x4 cell."""
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(W)
        self.qkv=nn.Linear(W,W*3)
        self.post=Residual(W)

    def forward(self,m,x,root,enabled=True):
        b=len(x)
        group=root[:,m.block] if enabled else m.block[None].expand(b,-1,-1)
        mask=(group[...,None]==group[:,:,None,:]).reshape(-1,1,16,16)
        nodes=x[:,m.block].reshape(-1,16,W)
        q,k,v=self.qkv(self.norm(nodes)).reshape(-1,16,3,HEADS,DIMS).permute(2,0,3,1,4).unbind(0)
        dot=(q@k.transpose(-1,-2)).float()*(DIMS**-.5)
        weights=dot.masked_fill(~mask,-1.e12).softmax(-1).to(v.dtype)
        z=(weights@v).transpose(1,2).reshape(-1,16,W)
        y=self.post(nodes,z)
        return y.reshape(b,m.n,W)[:,m.reorder]


class ParticleAttention(nn.Module):
    """One query per particle. Self and at most 20 live neighbors are the only keys."""
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(W)
        self.qkv=nn.Linear(W,W*3)
        self.edge_bias=nn.Linear(12,HEADS,bias=False)
        self.post=Residual(W)

    def forward(self,m,node,edge,active,enabled=True):
        q,k,v=self.qkv(self.norm(node)).view(len(node),m.n,3,HEADS,DIMS).unbind(2)
        mask=active[:,m.safe_inc]&m.slot_ok
        if not enabled:
            mask=torch.zeros_like(mask)
        # All three projections see the temporal and fragment-level contexts.
        dot=(q[:,:,None]*k[:,m.neighbors4]).float().sum(-1)*(DIMS**-.5)
        bias=self.edge_bias(edge).float()[:,m.safe_inc]
        scores=(dot+bias).masked_fill(~mask[...,None],-1.e12)
        self_score=(q*k).float().sum(-1)*(DIMS**-.5)
        a=torch.cat((scores,self_score[:,:,None]),2).softmax(2).to(v.dtype)
        msg=(a[:,:,:-1,:,None]*v[:,m.neighbors4]).sum(2)+a[:,:,-1,:,None]*v
        return self.post(node,msg.flatten(2))


class BondDecoder(nn.Module):
    """Symmetric cross-attention for each physical bond over its two endpoints and itself."""
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(12+12+MAT,W)
        self.context=nn.Linear(W,W)
        self.node_norm=nn.LayerNorm(W)
        self.kv=nn.Linear(W,2*W)
        self.norm=nn.LayerNorm(W)
        self.qkv=nn.Linear(W,3*W)
        self.post=Residual(W)
        self.read=nn.Sequential(nn.LayerNorm(W),nn.Linear(W,4))

    def forward(self,m,node,material,initial,edge):
        b=len(node)
        tokens=self.embed(torch.cat((initial,edge,material.float()),-1))
        n=self.node_norm(node)
        normalized=self.context(n)
        # Current coarse+neighbor context participates BEFORE local Q,K,V projections.
        seed=tokens+.5*(normalized[:,m.s]+normalized[:,m.d])
        q,own_k,own_v=self.qkv(self.norm(seed)).view(b,m.e,3,HEADS,DIMS).unbind(2)
        k,v=self.kv(n).view(b,m.n,2,HEADS,DIMS).unbind(2)
        a=(q*k[:,m.s]).float().sum(-1)
        c=(q*k[:,m.d]).float().sum(-1)
        e=(q*own_k).float().sum(-1)
        # The symmetric denominator also makes endpoint reversal stable under finite precision.
        h=DIMS**-.5
        hi=torch.maximum(e,torch.maximum(a,c))
        left,right,own=[((z-hi)*h).exp() for z in (a,c,e)]
        denom=left+right+own
        left,right,own=[(z/denom).to(v.dtype)[...,None] for z in (left,right,own)]
        attended=left*v[:,m.s]+right*v[:,m.d]+own*own_v
        return self.read(self.post(seed,attended.flatten(2))).float()


class FullTransformer(nn.Module):
    def __init__(self,law="H"):
        super().__init__()
        assert law in ("H","C")
        self.law=law
        self.node_time=Temporal(NODE_FRAME,W,MEMORY,True)
        self.bond_time=Temporal(EDGE_FRAME,MAT,len(LAGS))
        self.now=nn.Linear(8,W)
        self.cells=FragmentAttention()
        self.particles=ParticleAttention()
        self.bonds=BondDecoder()

    def encode_frame(self,history,forecast,access=FULL):
        return self.node_time(history.transpose(1,2),forecast,access.node_time)

    def encode_prefix(self,material,access=FULL):
        return self.bond_time(material,enabled=access.bond_time)

    def transition(self,m,time,mat,initial,node,edge,active,root,access=FULL):
        z=self.cells(m,time+self.now(node),root,access.region)
        x=self.particles(m,z,edge,active,access.neighbors)
        return self.bonds(m,x,mat,initial,edge)

    def forward(self,m,x,access=FULL):
        v=self.encode_frame(x["history"],x["forecast"],access)
        q=self.encode_prefix(x["material"],access)
        return self.transition(m,v,q,x["initial"],x["node"],x["edge"],x["active"],x["root"],access)


def decode(y,s,peak,law):
    """Constrain scalar readouts; never consult a reference material or event mask."""
    k=1.1+1.8*y[...,0].sigmoid()
    if law=="H":
        rate=F.softplus(y[...,1]-2.)*(1.+.5*y[...,3].tanh())
        dh=rate*(s-peak).clamp_min(0.)*100.+1.e-9
        inc=.00075*F.softplus(y[...,2]-1.)
    elif law=="C":
        mu=.04+.07*y[...,1].sigmoid()
        width=.00025+.013*y[...,3].sigmoid()
        dh=(F.softplus((s-mu)/width)-F.softplus((peak-mu)/width)).clamp_min(0.)+1.e-9
        inc=.075*(s-.55*mu).clamp_min(0.)*(1.+.25*y[...,2].tanh())
    else:
        raise ValueError(law)
    return k,dh,inc
