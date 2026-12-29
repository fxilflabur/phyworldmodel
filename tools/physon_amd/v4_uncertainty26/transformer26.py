"""Temporal evidence, geometric cross-attention and residual posterior decoding."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal
from interior19 import Exchange,layout,LIMIT
from grid19 import Brick
from common import SHAPES


def coordinates(m,padded):
    z=layout(m,padded)
    n,e=LIMIT[1:] if padded else (len(m.core),len(m.edges))
    z["vn"]=torch.arange(n,device=m.device)<len(m.core)
    z["ve"]=torch.arange(e,device=m.device)<len(m.edges)
    z["gather"]=z["attend"].transpose(-1,-2).masked_fill(~z["ve"][None,None],-1.e4)
    keys=("sites","edge","attend","gather","joint","vn","ve")
    return {k:z[k] for k in keys}


def training_geometry():
    z=[coordinates(Brick(shape,False,"cuda"),True) for shape in SHAPES[:4]]
    return {k:torch.stack([d[k] for d in z]) for k in z[0]}


class Inverse26(nn.Module):
    def __init__(self):
        super().__init__()
        self.nodes=Temporal(20,48,4)
        self.edges=Temporal(9,32,4)
        self.site=nn.Linear(48+20+9+18,64)
        self.link=nn.Linear(32+9+7+24,64)
        self.read=Exchange()
        self.scatter=Exchange()
        self.share=Exchange()
        self.refine=Exchange()
        self.local=Exchange()
        self.fraction=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,2))
        self.change=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,1))
        for layer in (self.fraction[-1],self.change[-1]):
            nn.init.normal_(layer.weight,std=.009)
            nn.init.zeros_(layer.bias)

    def forward(self,d,g):
        n,e=d["node"].float(),d["bond"].float()
        a,b=d["series_n"].float(),d["series_e"].float()
        sites=self.site(torch.cat((self.nodes(a).float(),a[:,:,-1],n,g["sites"]),2))
        edges=self.link(torch.cat((self.edges(b).float(),b[:,:,-1],e,g["edge"]),2))
        edges=self.read(edges,sites,g["attend"])
        sites=self.scatter(sites,edges,g["gather"])
        sites=self.share(sites,sites,g["joint"])
        edges=self.refine(edges,sites,g["attend"])
        sites=self.local(sites,edges,g["gather"])
        dmu,ds=self.fraction(sites).float().unbind(-1)
        mu=(n[...,0]+.31*dmu.tanh()).clamp(0.,1.)
        sd=(.25*n[...,1]*ds.clamp(-2.,2.).exp()).clamp(.015,.5)
        logits=e[...,1]+self.change(edges).float().squeeze(-1)
        return mu,sd,logits


def objective(net,d,g,i):
    q={k:v[i] for k,v in d.items()}
    z={k:v[q["kind"]] for k,v in g.items()}
    mu,sd,logits=net(q,z)
    err=mu-q["field"]
    target=q["gap"].float()
    cls=F.binary_cross_entropy_with_logits(logits,target,reduction="none")
    mse=(logits.sigmoid()-target).square()
    nll=sd.log()+.5*(err.detach()/sd).square()
    valid=z["vn"].float()
    edge=z["ve"].float()
    node=(105.*err.square()+.035*nll)*valid
    bond=(8.*cls+5.*mse)*edge
    return node.sum()/valid.sum()+bond.sum()/edge.sum()


def corrected(net,m,d):
    g=coordinates(m,False)
    q={k:v[None].expand(len(d["node"]),*v.shape) for k,v in g.items()}
    mu,sd,logits=net(d,q)
    p=logits.sigmoid()
    assert all(v.isfinite().all() for v in (mu,sd,p))
    return dict(material=mu,sd=sd,prob=p,uncertain=p)
