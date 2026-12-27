"""Original A3 goal metric, propagation of four-way control, and unchanged ranker."""
import math,copy
import torch
from torch import nn
from torch.nn import functional as F
from experiment import ACTIONS,FOUR
from trial import saveweight,S,digest,now,profile,RECORD,read

GOALS=tuple((early,late,t,p) for early in (0,1) for late in (0,1) for t in (.015,.040,.080) for p in (.05,.30))
G=len(GOALS)


def goal_vectors(device):
    goals=torch.tensor(GOALS,device=device)
    a,b=goals[:,:2].long().T
    te=F.one_hot(a,2).float()*.012+.001
    tl=F.one_hot(b,2).float()*(goals[:,2:3]-.01)+.01
    return torch.cat([te/.014,tl/.04,goals[:,3:4],F.one_hot(b,2).float()],1)


def objective(y,g):
    estimate=y[:,None,:,:4]/y.new_tensor([.014,.014,.040,.040])
    e=(estimate-g[None,:,None,:4]).abs().sum(-1)
    damage=(y[:,None,:,4:6]*g[None,:,None,5:7]).sum(-1)
    return .25*e+damage*g[None,:,None,4]/64.,e*.25,damage


def tokens(book,mode):
    ctx=book["context"]
    y=book["a2"]
    target=goal_vectors(y.device)
    forecast=objective(y,target)[0]
    signal=y/y.new_tensor([.014,.014,.04,.04,64.,64.,96.])
    if mode=="blind":
        signal=torch.zeros_like(signal)
        forecast=torch.zeros_like(forecast)
    proposal=torch.cat([signal[:,None].expand(-1,G,-1,-1),forecast[...,None]],-1)
    return (ctx.repeat_interleave(G,0),target.repeat(len(ctx),1),proposal.flatten(0,1))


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



class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Linear(24,48)
        self.goal=nn.Linear(7,48)
        self.model=nn.Linear(8,48)
        self.seq=nn.Parameter(.20*torch.randn(4,48))
        self.net=nn.Sequential(Block(48),Block(48),nn.LayerNorm(48))
        self.project=nn.Linear(48,1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self,ctx,target,candidates):
        z=torch.cat((self.state(ctx)[:,None],self.goal(target)[:,None],self.model(candidates)+self.seq),1)
        return candidates[:,:,7]+.20*self.project(self.net(z)[:,2:]).squeeze(-1)


def loss(y,true):
    err=y-true
    a=F.smooth_l1_loss(err-err.mean(-1,keepdim=True),torch.zeros_like(y),beta=.07)
    b=-(F.softmax(-true/.05,-1)*F.log_softmax(-y/.08,-1)).sum(-1).mean()
    return a+.03*b
