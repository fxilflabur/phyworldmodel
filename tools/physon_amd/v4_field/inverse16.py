"""Template-free readout of material fractions and pairwise absence on a known candidate mesh."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal,Residual
from observer13 import CausalBlock
from matter16 import Interior,choose_edges
from local15 import PerNode

class Cross(nn.Module):
    def __init__(self,query,source,width=64):
        super().__init__()
        self.q=nn.Linear(width,width)
        self.kv=nn.Linear(width,width*2)
        self.norm1=nn.LayerNorm(width)
        self.norm2=nn.LayerNorm(width)
        self.finish=Residual(width)
        d=(query[:,None,:]-source[None,:,:])
        self.register_buffer("radius",d.square().sum(-1)[None,None],persistent=False)
        self.scale=nn.Parameter(torch.linspace(.025,1.45,width//8).view(1,-1,1,1))

    def forward(self,q,s):
        b,n,w=q.shape
        a=self.q(self.norm1(q)).view(b,n,w//8,8).transpose(1,2)
        k,v=self.kv(self.norm2(s)).view(b,s.shape[1],2,w//8,8).permute(2,0,3,1,4).unbind(0)
        bias=-self.scale.abs()*self.radius
        z=F.scaled_dot_product_attention(a,k,v,attn_mask=bias.to(a.dtype))
        return self.finish(q,z.transpose(1,2).reshape(b,n,w))


class InternalTransformer(nn.Module):
    def __init__(self,m):
        super().__init__()
        g=Interior(m)
        surf=m.ref[g.faces]
        def encode(coords):
            return torch.cat((coords*.5,coords.square()*.25,torch.sin(coords*1.4),torch.cos(coords*1.4)),-1)
        self.register_buffer("face",encode(surf),persistent=False)
        self.register_buffer("center",encode(g.xyz),persistent=False)
        self.register_buffer("locations",torch.cat((encode(g.mid),g.direction,g.direction.abs()),1),persistent=False)
        self.register_buffer("a",g.a,persistent=False)
        self.register_buffer("b",g.b,persistent=False)
        self.register_buffer("scale",torch.tensor([.001,.002,.003,.004]).view(1,1,1,4,1),persistent=False)
        self.time=Temporal(12,48,4)
        self.face_input=nn.Linear(48+12,64)
        self.position=nn.Linear(12,64)
        self.site=nn.Parameter(torch.randn(36,64)*.12)
        self.cross=Cross(g.xyz,surf)
        self.trunk=CausalBlock(64)
        self.fine=Cross(g.xyz,surf)
        self.mix=CausalBlock(64)
        self.material=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,2))
        self.bond=nn.Linear(146,64)
        self.link=Cross(g.mid,g.xyz)
        self.edge=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,1))

    def forward(self,measure):
        # 114 exterior points x 3 loads x 4 times x (residual XYZ, support).
        y=measure.float()
        signals=torch.cat(((y[...,:3]/self.scale).clamp(-6.,6.),y[...,3:]),-1)
        sequence=signals.transpose(2,3).flatten(3)
        feat=self.time(sequence)
        outer=self.face_input(torch.cat((feat.float(),self.face.expand(len(y),-1,-1)),-1))
        q=(self.position(self.center)+self.site)[None].expand(len(y),-1,-1)
        z=self.trunk(self.cross(q,outer),False)
        z=self.mix(self.fine(z,outer),False)
        out=self.material(z).float()
        mean=out[...,0].sigmoid()
        sd=.025+.48*out[...,1].sigmoid()
        l,r=z[:,self.a],z[:,self.b]
        pair=self.bond(torch.cat((.5*(l+r),(l-r).abs(),self.locations.expand(len(y),-1,-1)),2))
        odds=self.edge(self.link(pair,z)).squeeze(-1).float()
        return mean,sd,odds


def decode(net,signals,prior,settings=(1.,.50)):
    mu,sd,logit=net(signals)
    any_obs=signals[...,3].gt(0).flatten(1).any(1)[:,None]
    known=torch.where(any_obs,mu,prior["mean"])
    ambiguity=torch.where(any_obs,sd,prior["sd"])
    miss=torch.where(any_obs,(logit/settings[0]).sigmoid(),prior["missing"])
    return dict(material=known,sd=ambiguity,prob=miss,absent=choose_edges(miss,settings[1]))


def candidate(estimate,prior,public,arm,setting):
    b=len(estimate["material"])
    mu=estimate["material"]
    sd=estimate["sd"]
    prob=estimate["prob"]
    absent=estimate["absent"]
    if arm=="paired":
        order=torch.arange(b,device=mu.device)^1
        mu,sd,prob,absent=[x[order] for x in (mu,sd,prob,absent)]
    if arm in ("prior","prior_live","links"):
        mu,sd=[prior[k].expand(b,-1) for k in ("mean","sd")]
    if arm in ("prior","prior_live","material"):
        prob=prior["missing"].expand(b,-1)
        absent=choose_edges(prob,setting[1])
    if arm=="uniform":
        mu=mu.mean(1,keepdim=True).expand_as(mu)
    return dict(material=mu,sd=sd,prob=prob,absent=absent)


@torch.no_grad()
def forecast16(geom,net,public,candidate,images=None,rig=None,body=None,local=None,gain=None):
    world=geom.chamber(public,net,candidate["material"],candidate["absent"])
    if images is None:
        return world.finish()
    mat=public["shell"].float().clone()
    mat[:,geom.core]=candidate["material"]
    stream=PerNode(rig,world,public,body,local,mat,"local",gain)
    for frame in images:
        stream.frame(frame)
    return stream.finish()
