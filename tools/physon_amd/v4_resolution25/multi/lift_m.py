"""Permutation-invariant material set context + the adapted FT25 temporal Transformer."""
import torch
from torch import nn
from model25 import LiftTransformer, physical_scale, apply
from fields_m import tokens


class MaterialSet(nn.Module):
    """One shared block, no slot embeddings. Accumulate the small K-set in double."""
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(2,32)
        self.norm = nn.LayerNorm(32)
        self.qkv = nn.Linear(32,96)
        self.post = nn.Linear(32,32)
        self.ff = nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.GELU(),nn.Linear(64,32))

    def forward(self,materials,probability):
        h = self.input(materials.double())
        b,k,_ = h.shape
        q,key,value = self.qkv(self.norm(h)).view(b,k,3,4,8).permute(2,0,3,1,4).unbind()
        weight = ((q@key.transpose(-2,-1))*(8**-.5)).softmax(-1)
        h = h+self.post((weight@value).transpose(1,2).reshape(b,k,32))
        h = h+self.ff(h)
        local = torch.bmm(probability.double(),h)
        pooled = h.mean(1,keepdim=True).expand_as(local)
        return torch.cat((local,pooled),2).float()


class TransferM(nn.Module):
    def __init__(self,use_set):
        super().__init__()
        self.temporal = LiftTransformer()
        self.use_set = use_set
        if use_set:
            self.catalog = MaterialSet().double()
            self.context = nn.Linear(64,64,bias=False)
            nn.init.zeros_(self.context.weight)

    def forward(self,features,probability,materials):
        b,n = features.shape[:2]
        t = self.temporal
        h = t.input(features.float().flatten(0,1))
        if self.use_set:
            h = h+self.context(self.catalog(materials,probability)).flatten(0,1)[:,None]
        y = t.blocks(h+t.clock.to(h.dtype))
        return t.read(y[:,-1]).float().reshape(b,n,6)


def objective(net,d,ix):
    y = net(d["features"][ix],d["probability"][ix],d["materials"][ix])
    err = ((y-d["target"][ix]).square()+.03**2).sqrt()-.03
    return .72*err[:,:150].mean()+.28*err[:,150:].mean()


def proposal(net,g,p,est,w):
    from matter16 import lab
    from predict25 import at_rest
    data = tokens(g,p,est,w)
    y = net(**data)*physical_scale(g)
    cold = at_rest(w)
    y = y.masked_fill(cold[:,None,None],0.)
    dx,dv = (lab(v,g.old.axes(p)) for v in y.chunk(2,-1))
    return apply(g,w,(dx,dv))
