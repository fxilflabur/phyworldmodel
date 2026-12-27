"""A geometry-conditioned Transformer with no learned specimen, site or edge IDs."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal,Residual
from grid19 import Brick

# Training padding bounds; inference builds the requested shape directly.
LIMIT=(140,48,326)


def fill(x,n):
    if x.shape[0]>n:
        raise ValueError(("Insufficient padding",x.shape,n))
    return torch.cat((x,x.new_zeros(n-len(x),*x.shape[1:])),0)


def pad_train(d):
    a,b,e=LIMIT
    n,s=d["signal"].shape[:2]
    core,edges=d["field"].size(1),d["gap"].size(1)
    if s>a or core>b or edges>e:
        raise ValueError((s,core,edges))
    out=dict(d)
    out["signal"]=F.pad(d["signal"],(0,0,0,0,0,0,0,a-s))
    out["skin"]=F.pad(d["skin"],(0,a-s))
    out["field"]=F.pad(d["field"],(0,b-core))
    out["gap"]=F.pad(d["gap"],(0,e-edges))
    out["nodes"]=(torch.arange(b)<core).expand(n,-1)
    out["links"]=(torch.arange(e)<edges).expand(n,-1)
    return out


def location(x,span):
    scaled=x/(.5*span)
    return torch.cat((x*.4,scaled,scaled.square(),torch.sin(x*1.4),torch.cos(x*1.4),
                      ((span-1.)*.5-x.abs())*.5),-1)


def bias(x,y,mask,directional):
    # Directional rows condition on proximity to six lines through the queried internal node.
    diff=y[None]-x[:,None]
    r2=diff.square().sum(-1)
    if directional:
        axial=torch.cat((diff,-diff),2).permute(2,0,1)
        off=r2[None]-axial.square()
        evidence=-1.6*off-.20*r2[None]-3.*(axial<.5)
        result=torch.cat((evidence,-.055*r2[None],-.72*r2[None]),0)
    else:
        result=-r2[None]*x.new_tensor([0.,.04,.16,.25,.40,.62,.95,1.5])[:,None,None]
    return result.masked_fill(~mask[None,None],-1.e4)


def layout(m,training=False):
    if m.cut:
        raise ValueError("Inference requires the initial exterior")
    a,c,e=LIMIT if training else (len(m.faces),len(m.core),len(m.edges))
    surf=fill(m.ref[m.faces],a)
    core=fill(m.xyz,c)
    valid=(torch.arange(c,device=m.device)<len(m.core))
    outer=(torch.arange(a,device=m.device)<len(m.faces))
    u,v=fill(m.u,e),fill(m.w,e)
    mid=.5*(core[u]+core[v])
    diff=core[v]-core[u]
    geom=torch.cat((location(mid,m.eta),diff,diff.abs()),-1)
    return dict(sites=location(core,m.eta),face=location(surf,m.eta),edge=geom,u=u,v=v,
                observe=bias(core,surf,outer,True),joint=bias(core,core,valid,False),
                attend=bias(mid,core,valid,False))


def profile(meshes):
    layouts=[layout(m,True) for m in meshes]
    return {k:torch.stack([v[k] for v in layouts]) for k in layouts[0]}


class Exchange(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.kv=nn.Linear(width,2*width)
        self.q=nn.Linear(width,width)
        self.norm1=nn.LayerNorm(width)
        self.norm2=nn.LayerNorm(width)
        self.nearness=nn.Parameter(torch.ones(1,8,1,1))
        self.output=Residual(width)

    def forward(self,z,src,mask):
        b,n,w=z.shape
        q=self.q(self.norm1(z)).reshape(b,n,8,8).transpose(1,2)
        k,v=self.kv(self.norm2(src)).reshape(b,src.size(1),2,8,8).permute(2,0,3,1,4).unbind(0)
        power=self.nearness.clamp(.1,5.)*mask
        h=F.scaled_dot_product_attention(q,k,v,attn_mask=power.to(q.dtype))
        return self.output(z,h.transpose(1,2).reshape(b,n,w))


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale",torch.tensor([.001,.002,.003,.004]).view(1,1,1,4,1),persistent=False)
        self.time=Temporal(12,48,4)
        self.surface=nn.Linear(48+18+5,64)
        self.start=nn.Linear(18+4,64)
        self.cross=Exchange()
        self.self1=Exchange()
        self.cross2=Exchange()
        self.self2=Exchange()
        self.material=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,2))
        self.merge=nn.Linear(2*64+24,64)
        self.near=Exchange()
        self.edge=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,1))

    def forward(self,signal,skin,table,geometry):
        b=signal.size(0)
        y=torch.cat(((signal[...,:3]/self.scale).clamp(-7.,7.),signal[...,3:]),-1)
        time=self.time(y.transpose(2,3).flatten(3))
        props=table.flatten(1)[:,None]
        face=torch.cat((geometry["face"],skin[...,None],props.expand(b,skin.size(1),-1),time.float()),2)
        src=self.surface(face)
        z=self.start(torch.cat((geometry["sites"],props.expand(b,geometry["sites"].size(1),-1)),2))
        z=self.cross(z,src,geometry["observe"])
        z=self.self1(z,z,geometry["joint"])
        z=self.cross2(z,src,geometry["observe"])
        z=self.self2(z,z,geometry["joint"])
        material=self.material(z).float()
        pick=lambda k:torch.gather(z,1,geometry[k][...,None].expand(-1,-1,64))
        a,c=pick("u"),pick("v")
        bond=self.merge(torch.cat(((a+c)*.5,(a-c).abs(),geometry["edge"]),2))
        odds=self.edge(self.near(bond,z,geometry["attend"])).squeeze(-1).float()
        return material[...,0].sigmoid(),.025+.48*material[...,1].sigmoid(),odds


def estimate(m,net,signal,p,prior,opt):
    if net is None:
        raise ValueError("A learned inverse model is required")
    m.validate(p)
    n=len(signal)
    if signal.shape!=(len(p["x"]),len(m.faces),3,4,4):
        raise ValueError("Expected an exterior response for every camera acquisition")
    shape={k:t[None].expand(n,*t.shape) for k,t in layout(m).items()}
    mu,sd,logit=net(signal,p["shell"][:,m.faces].float(),p["materials"],shape)
    visible=(signal[...,3]>0.).flatten(1).any(-1)[:,None]
    p0=default(m,n,prior,opt)
    f=torch.where(visible,mu,p0["material"])
    scale=torch.where(visible,sd,p0["sd"])
    gap=torch.where(visible,(logit/opt[0]).sigmoid(),p0["prob"])
    return dict(material=f,sd=scale,prob=gap,absent=gap>=opt[1])


def default(m,n,prior,opt):
    # Empirical pooled material and missing-edge marginals by canonical integer direction.
    vec=m.xyz[m.w]-m.xyz[m.u]
    d=vec.round().long()
    code=((d[:,0]+1)*9+(d[:,1]+1)*3+(d[:,2]+1))
    miss=m.ref.new_tensor(prior["directions"])[code].expand(n,-1)
    f=m.ref.new_full((n,len(m.core)),float(prior["mean"]))
    return dict(material=f,sd=torch.full_like(f,float(prior["sd"])),prob=miss,absent=miss>=opt[1])


def paired(z):
    j=torch.arange(len(z["material"]),device=z["material"].device)^1
    return {k:v[j] for k,v in z.items()}
