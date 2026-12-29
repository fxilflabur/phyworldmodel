"""The predictive interface accepts four exposures and the current forecast, never a reference."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal
from local15 import LocalAttention
from matter16 import specimen,lab
from rig13 import raster
from memory22 import jump

TIMES=(44,56,68,80)
LIMIT=224


def optical(rig,x,im,basis):
    im.check(len(x),x.device)
    synthetic=raster(rig,x,im.step)
    z,w,flux,_=rig.read(x,im)
    q,h,ideal,_=rig.read(x,synthetic)
    dx=z-q
    conflict=(flux-ideal).abs()
    valid=(w>0)&(h>0)&(conflict<1.3)&(dx.norm(dim=-1)<.11)
    weight=(w*h*valid)/(1.+conflict.square())
    mu=(dx*weight[...,None]).sum(1)/weight.sum(1).clamp_min(.2)[...,None]
    spread=((dx-mu[:,None]).square().sum(-1)*weight).sum(1)/weight.sum(1).clamp_min(.2)
    index=rig.surface
    m=rig.mesh
    y=x.new_zeros(len(x),m.n,6)
    y[:,index,:3]=specimen(mu,basis)*160.
    y[:,index,3]=weight.mean(1)
    y[:,index,4]=spread.sqrt()*160.
    y[:,index,5]=valid.float().mean(1)
    return y.clamp(-8.,8.)


def inputs(m,rig,p,est,w,images):
    if w.step!=80 or w.net is None or tuple(im.step for im in images)!=TIMES:
        raise ValueError("Four ordered images are required at the post-impact checkpoint")
    basis=m.axes(p)
    fields=p["shell"].float().clone()
    fields[:,m.core]=est["material"]
    sd=fields.new_zeros(fields.shape)
    sd[:,m.core]=est["sd"]
    tags=m.ref[None].expand(len(fields),-1,-1)*.45
    actor=m.right[None].expand(len(fields),-1).float()
    hidden=m.mask[None].expand_as(fields).float()
    data=[]
    last=None
    for im in images:
        x,v,_=w.frames[im.step]
        optical_state=optical(rig,x,im,basis)
        if last is None:
            last=optical_state
        both=((last[...,3]>0.)&(optical_state[...,3]>0.)).float()
        change=(optical_state[...,:3]-last[...,:3])*both[...,None]
        known=w.first>im.step
        support=m.neighborhood(torch.ones_like(fields[:,m.a]),known)
        node=specimen(x-p["x"]-p["v"]*(im.step*.01),basis)
        velocity=specimen(v-p["v"],basis)
        info=torch.stack((both,fields,sd*4.,actor,hidden,(1.-support)*5.),2)
        data.append(torch.cat((optical_state,change,tags,node*5.,velocity*2.,info),2).clamp(-8.,8.))
        last=optical_state
    # Live path attention is computed solely from the predicted graph at the checkpoint.
    b=len(fields)
    adj=torch.eye(m.n,device=m.device,dtype=torch.bool)[None].expand(b,-1,-1).clone()
    adj[:,m.a,m.b]=w.live
    adj[:,m.b,m.a]=w.live
    return dict(features=torch.stack(data,2),adj=adj,valid=torch.ones(b,m.n,device=m.device,dtype=torch.bool))


class Recovery(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal=Temporal(24,48,4)
        self.embed=nn.Linear(48+24,64)
        self.local=LocalAttention(64)
        self.context=LocalAttention(64)
        self.back=LocalAttention(64)
        self.decode=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,8))
        nn.init.normal_(self.decode[-1].weight,std=.007)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self,x,adj,valid):
        now=x[:,:,-1]
        z=self.embed(torch.cat((self.temporal(x).float(),now),2))
        z=self.local(z,adj)
        z=self.context(z,valid[:,None,:])
        y=self.decode(self.back(z,adj)).float()
        dx=(now[...,:3]/160.)*(1.3*y[...,6:7].sigmoid())+.024*y[...,:3].tanh()
        dv=now[...,6:9]/19.2*y[...,7:8].sigmoid()+.20*y[...,3:6].tanh()
        visible=(x[...,3]>0).any(1).any(1)
        return torch.cat((dx,dv),2)*visible[:,None,None]*valid[...,None]


def explicit(x):
    v=x[:,:,-1]
    return torch.cat((v[...,:3]/160.,(v[...,6:9]/19.2).clamp(-.18,.18)),2)


def predict(model,data):
    if model is None:
        return explicit(data["features"])
    return model(data["features"].float(),data["adj"],data["valid"])


def correct(m,p,w,correction,settings):
    if w.step!=80 or w.net is None or correction.shape!=(len(w.x),m.n,6) or not correction.isfinite().all():
        raise ValueError("Invalid post-impact measurement update")
    pos,vel=settings
    if not (0<=pos<=1.4 and 0<=vel<=1.4):
        raise ValueError("Unregistered gain")
    dx,dv=correction.split(3,-1)
    axes=m.axes(p)
    return jump(w,lab((dv*vel).clamp(-.20,.20),axes),lab((dx*pos).clamp(-.05,.05),axes))


def objective(net,d,i):
    valid=d["valid"][i]
    pred=net(d["features"][i].float(),d["adj"][i],valid)
    dx,dv=(pred-d["target"][i].float()).split(3,-1)
    rho=lambda z:(torch.sqrt(1.+z.square())-1.).mean(2)
    loss=.70*rho(dx*650.)+.45*rho(dv*55.)+.65*rho((dx+.17*dv)*300.)
    return (loss*valid).sum()/valid.float().sum().clamp_min(1.)


def pad(z):
    n=LIMIT-z["valid"].size(1)
    if n<0:
        raise ValueError("Training graph too large")
    y=dict(features=F.pad(z["features"],(0,0,0,0,0,n)),target=F.pad(z["target"],(0,0,0,n)),
           adj=F.pad(z["adj"],(0,n,0,n)),valid=F.pad(z["valid"],(0,n)))
    # Only padding self-loops, so padded queries have a legal attention row.
    y["adj"].diagonal(dim1=1,dim2=2).fill_(True)
    return y
