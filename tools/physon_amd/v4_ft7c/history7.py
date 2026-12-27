"""FT7C measurement tokens. Each bond retains up to four external observations, not simulated frames."""
import copy
import torch
from torch import nn
from transformer4 import Residual
from observer7 import BASE,Observer

BRANCHES=("L","T","G","H")
D=16
DEPTH=4
N_FEATURES=16+5+26


def token(prior,m,a,node):
    z,estimate,logit=prior.material(m,a,node,None,False)
    k,c,sk,sc,q=estimate.unbind(-1)
    response=torch.stack(((k-2.)/.32,(c-.072)/.012,sk/.32,sc/.012,logit/4.),-1)
    return torch.cat((z.float()*.4,response,a["edge"].float()),-1)


class Evidence(nn.Module):
    """Capacity-matched measurement encoders with explicit visibility and history masks."""
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(N_FEATURES,D)
        self.query=nn.Parameter(torch.randn(2,8)*.2)
        self.read_scene=nn.Linear(D,2*D)
        self.scene_prior=nn.Parameter(torch.randn(D)*.03)
        self.local_prior=nn.Parameter(torch.randn(D)*.03)
        self.merge=Residual(D)
        self.age=nn.Parameter(torch.randn(5,D)*.05)
        self.norm=nn.LayerNorm(D)
        self.q=nn.Linear(D,D)
        self.kv=nn.Linear(D,D*2)
        self.post=Residual(D)
        self.output=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,5))
        nn.init.normal_(self.output[-1].weight,std=.004)
        nn.init.zeros_(self.output[-1].bias)

    def pool(self,z,touch,allow):
        b,n,_=z.shape
        # The identical learned summary query is given only a prior token in the local control.
        prior=self.scene_prior[None,None].expand(b,1,D)
        values=torch.cat((prior,z),1) if allow else prior
        mask=torch.ones((b,1),device=z.device,dtype=torch.bool)
        valid=torch.cat((mask,touch),1) if allow else mask
        key,val=self.read_scene(values).reshape(b,-1,2,2,8).unbind(2)
        logits=(key*self.query).float().sum(-1)*(8**-.5)
        weights=logits.masked_fill(~valid[...,None],-1.e12).softmax(1)
        pooled=(weights[...,None]*val).sum(1).flatten(-2)
        return self.merge(z,pooled[:,None])

    def forward(self,branch,raw,touch,old=None):
        assert branch in BRANCHES and raw.shape[-1]==N_FEATURES
        b,e=touch.shape
        z=self.pool(self.embed(raw.float()),touch,branch in ("G","H"))
        if old is None:
            old=raw.new_zeros(b,e,DEPTH*(D+1),dtype=torch.float32)
        old4=old.view(b,e,DEPTH,D+1)
        curr=torch.cat((z.float(),touch.float()[...,None]),-1)
        proposed=torch.cat((old4[:,:,1:],curr[:,:,None,:]),2)
        history=torch.where(touch[...,None,None],proposed,old4)
        available=proposed[...,D]>0
        if branch in ("L","G"):
            available=torch.cat((torch.zeros_like(available[:,:,:3]),available[:,:,3:]),2)
        prior=self.local_prior[None,None,None].expand(b,e,1,D)
        seq=torch.cat((prior,proposed[...,:D]),2)+self.age
        active=torch.cat((torch.ones_like(touch[...,None]),available),2)
        norm=self.norm(seq)
        q=self.q(norm[:,:,-1]).reshape(b,e,1,2,8)
        keys,values=self.kv(norm).reshape(b,e,5,2,2,8).unbind(3)
        scores=(q*keys).float().sum(-1)*(8**-.5)
        weights=scores.masked_fill(~active[...,None],-1.e12).softmax(2)
        context=(weights[...,None].to(values.dtype)*values).sum(2).flatten(-2)
        y=self.output(self.post(z,context)).float()
        base=raw[...,16:21].float()
        k=(2.+.32*base[...,0]+.35*y[...,0].tanh()).clamp(1.05,3.)
        c=(.072+.012*base[...,1]+.015*y[...,1].tanh()).clamp(.028,.119)
        sk=(.32*base[...,2]*(.8*y[...,2].tanh()).exp()).clamp(.05,.65)
        sc=(.012*base[...,3]*(.8*y[...,3].tanh()).exp()).clamp(.0015,.026)
        logit=4.*base[...,4]+y[...,4]
        est=torch.stack((k,c,sk,sc,logit.sigmoid()),-1)
        return history.flatten(-2),est,logit


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        layer=Evidence()
        self.heads=nn.ModuleDict({k:copy.deepcopy(layer) for k in BRANCHES})


class Enhanced(nn.Module):
    """The exact same recurrent world writes the new posterior into its constitutive step."""
    def __init__(self,prior,head,branch):
        super().__init__()
        self.prior=prior
        self.head=head
        self.branch=branch

    def motion(self,m,a):
        return self.prior.motion(m,a)

    def material(self,m,a,node,old,remember=True):
        raw=token(self.prior,m,a,node)
        return self.head(self.branch,raw,a["touch"],old)
