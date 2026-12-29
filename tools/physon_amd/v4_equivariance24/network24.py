"""One material-set Transformer for arbitrary K, with per-material equivariant queries.

All geometry and exposure positions are typed. A material slot has no index, name, or rank.
"""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal,Residual
from interior19 import Exchange,layout


def reduce_terms(values,axis,exact):
    if exact:
        return values.sum(axis,dtype=torch.float64).float()
    return values.float().sum(axis)


def normalized(logits,mask,exact):
    z=logits.float().masked_fill(~mask,-torch.inf)
    unscaled=torch.exp(z-z.amax(-1,keepdim=True))
    return unscaled/reduce_terms(unscaled,-1,exact).unsqueeze(-1).clamp_min(1.e-9)


class SetAttention(nn.Module):
    """Masked attention over material tokens; no positional encoding in the set."""
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.post=Residual(width)
        self.width=width

    def forward(self,tokens,mask):
        b,n,k,d=tokens.shape
        q,h,v=self.qkv(self.norm(tokens)).reshape(b,n,k,3,d//8,8).permute(3,0,1,4,2,5).unbind(0)
        score=(q[...,None,:]*h[...,None,:,:]).float().sum(-1)*(8.**-.5)
        weights=normalized(score,mask[:,None,None,None,:],not self.training)
        msg=reduce_terms(weights[...,None]*v.float().unsqueeze(-3),-2,not self.training)
        msg=msg.transpose(2,3).reshape(b,n,k,d).to(tokens.dtype)
        return self.post(tokens,msg)*mask[:,None,:,None]


class Field24(nn.Module):
    def __init__(self,slots=False):
        super().__init__()
        self.slots=slots
        self.register_buffer("scale",torch.tensor([.001,.002,.003,.004]).view(1,1,1,4,1),persistent=False)
        self.visible_time=Temporal(12,48,4)
        self.face=nn.Linear(48+12+18+4+8,64)
        self.node_time=Temporal(12,32,4)
        self.core=nn.Linear(32+12+18+8,64)
        self.incoming=Exchange()
        self.near=Exchange()
        self.focus=Exchange()
        self.connect=Exchange()
        self.material=nn.Linear(12,32)
        self.set1=SetAttention(32)
        self.typed=Temporal(6,24,4)
        self.match=nn.Linear(64+32+24+6,48)
        self.set2=SetAttention(48)
        self.mass=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,1))
        self.integrate=nn.Linear(48,64)
        self.edge_time=Temporal(9,32,4)
        self.bond=nn.Linear(128+24+32+9,64)
        self.contact=Exchange()
        self.estimate=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,1))
        j=torch.arange(32,dtype=torch.float32)[:,None]
        code=torch.sin((j+1.)*torch.linspace(.11,1.32,32)[None])
        self.register_buffer("indices",code,persistent=False)

    def encode(self,t,mask):
        exact=not self.training
        count=mask.sum(1).float().view(-1,1)
        w=mask[...,None]
        mean=reduce_terms(t*w,1,exact)/count
        centered=t-mean[:,None]
        sigma=(reduce_terms(centered.square()*w,1,exact)/count+.0009).sqrt()
        contrast=centered/sigma[:,None]
        vec=torch.cat((t,centered*2.,contrast,t.square(),mean[:,None].expand_as(t),sigma[:,None].expand_as(t)),2)
        state=self.material(vec)
        if self.slots:
            state=state+.50*self.indices[:t.size(1)][None].to(state.dtype)
        encoded=self.set1(state[:,None],mask).squeeze(1)
        lower=t.masked_fill(~w,2.).amin(1)
        upper=t.masked_fill(~w,-1.).amax(1)
        context=torch.cat((mean,sigma,lower,upper),1)
        return encoded,context

    def forward(self,signal,skin,table,mask,node,typed,link,g):
        b,n,_,_=node.shape
        k=table.shape[1]
        time_seq=torch.cat(((signal[...,:3]/self.scale).clamp(-7.,7.),signal[...,3:]),-1)
        x=time_seq.transpose(2,3).flatten(3)
        h=self.visible_time(x)
        proto,context=self.encode(table,mask)
        desc=torch.gather(table,1,skin.long()[...,None].expand(-1,-1,2))
        surface_id=(desc-context[:,None,:2])/context[:,None,2:4]
        if self.slots:
            surface_id=surface_id+.35*skin[...,None].float()
        features=torch.cat((h.float(),x[:,:,-1],g["face"],desc,surface_id,
                             context[:,None].expand(-1,len(g["face"][0]),-1)),2)
        src=self.face(features)
        t=self.node_time(node)
        z=self.core(torch.cat((t.float(),node[:,:,-1],g["sites"],context[:,None].expand(-1,n,-1)),2))
        z=self.incoming(z,src,g["observe"])
        z=self.near(z,z,g["joint"])
        z=self.focus(z,src,g["observe"])
        z=self.connect(z,z,g["joint"])
        dt=self.typed(typed.flatten(1,2)).reshape(b,n,k,24)
        candidates=self.match(torch.cat((z[:,:,None,:].expand(-1,-1,k,-1),proto[:,None].expand(-1,n,-1,-1),
                                         dt,typed[:,:,:,-1]),-1))
        candidates=self.set2(candidates,mask)
        logits=self.mass(candidates).float().squeeze(-1)
        composition=normalized(logits,mask[:,None,:],not self.training)
        pooled=reduce_terms(candidates.float()*composition[...,None],2,not self.training)
        z=z+self.integrate(pooled)
        take=lambda key:z.gather(1,g[key][...,None].expand(-1,-1,64))
        i,j=take("u"),take("v")
        edge=self.edge_time(link)
        y=self.bond(torch.cat(((i+j)*.5,(i-j).abs(),g["edge"],edge,link[:,:,-1]),2))
        gaps=self.estimate(self.contact(y,z,g["attend"])).squeeze(-1).float()
        return logits,gaps


def make_features(m,p,image,aux):
    return dict(signal=image,skin=p["shell"][:,m.faces],materials=p["materials"],
                mask=torch.ones(p["materials"].shape[:2],device=m.device,dtype=torch.bool),**aux)


def predict(m,model,d,temperature=1.,threshold=.45):
    b,k=d["materials"].shape[:2]
    geo={a:t[None].expand(b,*t.shape) for a,t in layout(m).items()}
    raw,gap=model(d["signal"],d["skin"],d["materials"],d["mask"],d["node"],d["typed"],d["link"],geo)
    visible=(d["signal"][...,3]>0).flatten(1).any(1)[:,None]
    scores=normalized(raw/temperature,d["mask"][:,None],True)
    default=d["mask"].float()/d["mask"].sum(1,keepdim=True)
    prob=torch.where(visible[:,:,None],scores,default[:,None])
    # Empty exposures carry no object-specific evidence; no speculative hard cuts.
    p=torch.where(visible,gap.sigmoid(),torch.full_like(gap,.10))
    return dict(prob=prob,gaps=p,absent=p>=threshold)


def infer(m,rig,p,frames,physics,model,settings,matched=False):
    from world24 import observe
    from signals24 import basis
    image=observe(m,rig,p,physics,frames,matched)
    evidence=basis(m,p,physics,image)
    return predict(m,model,make_features(m,p,image,evidence),*settings)


def loss(model,d,geo,ix):
    k=d["materials"][ix].size(1)
    mask=d["mask"][ix]
    table=d["materials"][ix]
    spatial={key:value[d["shape"][ix]] for key,value in geo.items()}
    logits,gaps=model(d["signal"][ix].float(),d["skin"][ix],table,mask,d["node"][ix].float(),
                      d["typed"][ix].float(),d["link"][ix].float(),spatial)
    prob=normalized(logits,mask[:,None],False)
    truth=d["prob"][ix]
    target=d["absent"][ix].float()
    sites=d["sites"][ix].float()
    valid=d["edges"][ix].float()
    frac=(prob-truth).square().sum(-1)
    property_error=((prob-truth)@table).float().square().sum(-1)
    kl=(truth*((truth+.000001).log()-(prob+.000001).log())).sum(2)
    bce=F.binary_cross_entropy_with_logits(gaps,target,reduction="none")
    brier=(gaps.sigmoid()-target).square()
    average=lambda x,m:(x*m).sum()/m.sum().clamp_min(1.)
    return average(2.1*frac+2.8*property_error+.20*kl,sites)+average(bce+.4*brier,valid)
