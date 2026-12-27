"""3-D material-pair spatial Transformer and causal bond-history Transformer."""
import torch
from torch import nn
from transformer4 import Temporal,Residual


class PairAttention(nn.Module):
    """Three material-pair tokens for 00, 01 and 11, shared by all corresponding edges."""
    def __init__(self):
        super().__init__()
        self.endpoint=nn.Linear(2,32)
        self.pair=nn.Linear(4,32)
        self.norm=nn.LayerNorm(32)
        self.kv=nn.Linear(32,64)
        self.q=nn.Linear(32,32)
        self.post=Residual(32)
        self.read=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,5))

    def forward(self,materials):
        left,right=materials.unbind(1)
        a,b=torch.stack((left,left,right),1),torch.stack((left,right,right),1)
        t=self.pair(torch.cat(((a+b)*.5,(a-b).abs()),-1))
        endpoints=self.endpoint(torch.stack((a,b),2))
        tokens=torch.cat((endpoints,t[:,:,None]),2)
        kv=self.kv(self.norm(tokens)).view(len(a),3,3,2,4,8)
        key,val=kv.unbind(3)
        q=self.q(self.norm(t)).reshape(len(a),3,1,4,8)
        weights=((q*key).float().sum(-1)*(8**-.5)).softmax(2)
        summary=(val*weights[...,None]).sum(2).flatten(-2)
        out=self.read(self.post(t,summary)).float()
        p=out.sigmoid()
        return torch.stack((12.+50.*p[...,0],.03+.115*p[...,1],100.+200.*p[...,2],
                            2.+6.*p[...,3],.10+.70*p[...,4]),-1)


class VolumeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.material=PairAttention()
        self.history=Temporal(5,16,4)
        self.delta=nn.Sequential(nn.LayerNorm(16),nn.Linear(16,2))
        nn.init.zeros_(self.delta[-1].bias)
        nn.init.normal_(self.delta[-1].weight,std=.003)

    def encode(self,materials):
        return self.material(materials)

    def response(self,properties,sequence):
        h=self.history(sequence.float())
        correction=self.delta(h).float().tanh()
        return (properties[...,0]*(1.+.30*correction[...,0]),
                properties[...,1]*(1.+.08*correction[...,1]),properties[...,4])
