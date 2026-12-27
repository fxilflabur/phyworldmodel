"""Transformer value of a second, distinct measurement. A proposal never sees unselected gauges."""
import torch
from torch import nn
from torch.nn import functional as F
from trial import LINE,RECORD,S,inherited,read,now
from perception import Block,World,fetch,predict
from training import launch,FIT,DEV
from analysis_shared import details
from bank import load

JOINT=LINE=="j"
D=48
SECOND=tuple(tuple(j for j in range(6) if j!=i) for i in range(6))


def files(include_policy=False):
    weights={} if JOINT else {k:v for r in details(RECORD,"c-fit") for k,v in r["weights"].items()}
    if include_policy:
        for r in details(RECORD,LINE+"-policy"):
            weights.update(r["weights"])
    return weights


def parents():
    if JOINT:
        x=read(RECORD/"receipt.json")["weights"]
        assert x==inherited()
        return x
    return files()


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.geo=nn.Linear(4,D)
        self.mission=nn.Linear(6,D)
        self.read=nn.Linear(23,D)
        self.location=nn.Parameter(.25*torch.randn(6,D))
        self.slot=nn.Parameter(.25*torch.randn(1,D))
        self.net=nn.Sequential(Block(D),Block(D),Block(D),nn.LayerNorm(D))
        self.value=nn.Linear(D,1)
        self.register_buffer("choose",torch.tensor(SECOND))

    def forward(self,geo,task,first,obs):
        token=self.location[first]+self.read(obs)+self.slot
        z=torch.stack((self.geo(geo),self.mission(task),token),1)
        seq=torch.cat((z,self.location[self.choose[first]]),1)
        return self.value(self.net(seq)[:,3:]).squeeze(-1).float()


def requests(device,material):
    if material:return torch.zeros(1,6,device=device)
    from mission import requests as goals
    return goals(device)


def precommit(net,g,goals):
    n=len(g);k=len(goals)
    first=torch.arange(6,device=g.device).repeat(n*k)
    tasks=goals.repeat(n,1)
    prior=net(g.repeat_interleave(k*6,0),tasks.repeat_interleave(6,0),first,g.new_zeros(n*k*6,23))
    a=prior.view(n,k,30).argmin(2)
    return a//5,a


def adapt(net,g,goals,first,s):
    # Input s contains only the measured first observation for that source and goal.
    n=len(g);k=len(goals)
    assert s.shape==(n,k,22)
    obs=torch.cat([s,s.new_ones(n,k,1)],2).flatten(0,1)
    value=net(g.repeat_interleave(k,0),goals.repeat(n,1),first.flatten(),obs)
    return first*5+value.argmin(1).view(n,k)


def routes(net,g,goals,observed):
    first,blind=precommit(net,g,goals)
    idx=torch.arange(len(g),device=g.device)[:,None]
    signal=observed[idx,first+1,0]
    active=adapt(net,g,goals,first,signal)
    assert torch.equal(active//5,blind//5)
    return first+1,blind+7,active+7


def targets(z,p,y):
    if not JOINT:
        # Each row is material error in the physical state left by that exact ordered pair.
        value=(p[:,7:]-z["param"][:,7:]).abs().mean((2,3))[:,None,:]
    else:
        from mission import executed
        value=executed(z,y)["total"][:,:,7:]
    return value


@torch.no_grad()
def policy_data(seed,split,count,weights):
    z=load(split,count)
    world=fetch(World(),"world",seed,weights)
    g=z["geo"]
    p,y,s=predict(world,g,8,z["read"])
    cost=targets(z,p,y)
    task=requests(g.device,not JOINT)
    n,k,_=cost.shape
    assert (k==len(task)) and torch.isfinite(cost).all()
    # Both lanes share the same realized table. No sensor ever appears in the precommit lane.
    h=s[:,1:7,0].repeat_interleave(k,0).flatten(0,1)
    h=torch.cat([h,h.new_ones(len(h),1)],1)
    center=cost-cost.mean(-1,keepdim=True)
    risk=center.view(-1,5)
    scale=.075 if JOINT else .018
    q=torch.cat([risk,risk-risk.mean(-1,keepdim=True)],0)/scale
    return (g.repeat_interleave(k*6,0).repeat(2,1),task.repeat(n,1).repeat_interleave(6,0).repeat(2,1),
            torch.arange(6,device=g.device).repeat(n*k*2),torch.cat([torch.zeros_like(h),h]),q)


def loss(net,g,task,position,h,t):
    pred=net(g,task,position,h)
    centered=pred-pred.mean(1,keepdim=True)*h[:,-1:]
    mse=(centered-t).square().mean()
    err=t.gather(1,pred.argmin(1,keepdim=True)).mean()
    return torch.stack([mse,mse,err,centered.abs().mean()])


def fit(seed,pilot=False):
    t=now();weights=parents()
    data=policy_data(seed,"policy",512 if pilot else FIT,weights)
    val=policy_data(seed,"policydev",DEV,weights)
    prep=now()-t
    sizes=(512,1024,2048) if JOINT else (128,256,512)
    bs=sizes if pilot else read(RECORD/(LINE+"-pspeed")/"pspeed_101.json")["result"]["batch"]
    tag="goal" if JOINT else "probe"
    return dict(launch(tag,seed,Probe,loss,data,val,bs,12 if JOINT else 32,.001,pilot),io_s=prep)
