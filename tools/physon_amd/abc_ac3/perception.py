"""All-Transformer material and response estimation from the causal read interface only."""
import torch
from torch import nn
from torch.nn import functional as F
from plate import Plate
from trial import W,S,RECORD,LINE,read,digest

D=64
PATHS=((-1,-1),)+tuple((i,-1) for i in range(6))+tuple((i,j) for i in range(6) for j in range(6) if i!=j)
OUT_SCALE=(.065,.15,2.,.045)


def instruments(geo,width):
    """Public gauge sensitivity in a *nominal*, homogeneous plate, no true material or readings."""
    m=Plate(width,device=geo.device)
    gap,notch,side,_=geo.T
    broken=(side[:,None]*m.mids[:,0]>(width-1)/2-notch[:,None]*width/2)&((m.mids[:,1]-2*gap[:,None]).abs()<.10)
    live=(~broken).float()
    zone=((m.ref[:,0]+(width-1)/2)*4/width).long()
    ez=((m.mids[:,0]+width/2)*4/width).long().clamp(0,3)
    a=.12+.88*F.one_hot(zone,4).float().T
    shape=torch.cat([a,(a[0:1]+a[1:2])*.5,(a[2:3]+a[3:4])*.5])[...,None]*m.axis
    wave=geo.new_tensor([.26,.52,.77,1.,.72,.38,0.])
    x=m.ref+.016*wave[None,:,None,None]*shape[:,None]
    st,unit=m.geometry(x.flatten(0,1))
    affinity=((shape[:,m.d]-shape[:,m.s])[:,None]*unit.view(6,7,-1,2)).sum(-1)
    resp=4.*st.view(6,7,-1)*affinity/width
    nominal=(live@resp.flatten(0,1).T).view(-1,6,7)
    basis=torch.einsum("ne,pe,ez->npz",live,resp[:,3],F.one_hot(ez,4).float())
    basis=basis/nominal[:,:,3,None].clamp_min(.01)
    assert torch.all(nominal[:,:,3]>.03)
    return nominal,basis


def sensors(nominal,basis,path,signal):
    """Two time-ordered gauge tokens, zero-filled where no measurement was requested."""
    assert len(path)==len(signal) and path.shape[1:]==(2,) and signal.shape[1:]==(2,7)
    idx=torch.arange(len(path),device=signal.device)[:,None]
    ids=path.clamp_min(0)
    ref=nominal[idx,ids]
    density=basis[idx,ids]
    centered=signal-ref
    scale=(ref*centered).sum(-1,keepdim=True)/ref.square().sum(-1,keepdim=True).clamp_min(1.e-8)
    slope=(centered-scale*ref)/.012
    info=torch.cat([F.one_hot(ids,6).float(),density,scale*4.,scale*density*4.,slope],-1)
    return torch.where((path>=0)[...,None],info,torch.zeros_like(info))


def features(geo,width,readings):
    # Each row of the batch is scored independently. No pooling across path or source.
    n,p=readings.shape[:2]
    assert p==len(PATHS)
    nominal,basis=instruments(geo,width)
    path=torch.tensor(PATHS,device=geo.device).repeat(n,1)
    obs=sensors(nominal.repeat_interleave(p,0),basis.repeat_interleave(p,0),path,readings.flatten(0,1))
    return geo.repeat_interleave(p,0),obs


class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))

    def forward(self,x):
        n,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(n,t,3,4,d//4).transpose(1,3).unbind(2)
        y=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,t,d)
        x=x+self.out(y)
        return x+self.ff(x)


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.geo=nn.Linear(4,D)
        self.obs=nn.Linear(22,D)
        self.slot=nn.Parameter(.20*torch.randn(2,D))
        self.region=nn.Parameter(.25*torch.randn(4,D))
        self.level=nn.Parameter(.25*torch.randn(4,D))
        self.action=nn.Parameter(.25*torch.randn(1,D))
        self.attn=nn.Sequential(*[Block(D) for _ in range(4)],nn.LayerNorm(D))
        self.material=nn.Linear(D,2)
        self.response=nn.Linear(D,16)
        self.register_buffer("scale",torch.tensor(OUT_SCALE))

    def forward(self,g,s):
        n=len(g)
        command=(self.region[:,None]+self.level[None]+self.action).flatten(0,1)
        query=torch.cat([self.region,command],0)
        token=torch.cat([self.geo(g)[:,None],self.obs(s)+self.slot,query[None].expand(n,-1,-1)],1)
        features=self.attn(token)
        material=1.+.2*self.material(features[:,3:7]).float()
        result=self.response(features[:,7:]).float().view(n,16,4,4)*self.scale
        return material,result


def fetch(module,label,seed,hashes=None,local=False):
    where=(W.parents[1]/"inherited") if LINE=="j" and not local else S/"models"
    path=where/f"{label}_{seed}.pt"
    if hashes is not None:assert digest(path)==hashes[path.name]
    state=torch.load(path,map_location="cpu",weights_only=True)
    module.load_state_dict(state["state"])
    return module.cuda().eval().requires_grad_(False)


@torch.no_grad()
def predict(model,geo,width,readings):
    g,s=features(geo,width,readings)
    result=[model(g[j:j+1024],s[j:j+1024]) for j in range(0,len(g),1024)]
    p,y=[torch.cat(items).view(len(geo),len(PATHS),*items[0].shape[1:]) for items in zip(*result)]
    # A final action cannot yield negative counts or negative absolute motion.
    y[...,2:]=y[...,2:].clamp_min(0.)
    return p,y,s.view(len(geo),len(PATHS),2,-1)
