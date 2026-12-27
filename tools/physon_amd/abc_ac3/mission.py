"""A3 x C3: causal goal ranking and a separate reference valuation of executed trajectories."""
import torch
from torch.nn import functional as F

GOALS=tuple((i,target,budget) for i in range(4) for target in (.14,.23,.32) for budget in (2,3))
G=len(GOALS)


def requests(device):
    a=torch.tensor(GOALS,device=device)
    return torch.cat((F.one_hot(a[:,0].long(),4).float(),(a[:,1:2]-.23)/.09,a[:,2:]-2.),1)


def terms(y):
    # y indexes specimen, observed path, candidate action, region, output channel.
    # All command-dependent scoring is public, with no measurement costs needed once the path is fixed.
    n,p=y.shape[:2]
    task=torch.tensor(GOALS,device=y.device)
    zone,goal,cap=task.T
    met=y.index_select(3,zone.long()).permute(0,3,1,2,4)
    early,late,own,_=met.unbind(-1)
    off=y[...,2].sum(-1)[:,None]-own
    level=torch.arange(16,device=y.device)%4
    target=goal[None,:,None,None]
    miss=(late-target).abs()
    track=.2*(early-.26*target).abs()/.07+.6*miss/.24
    fracture=.2*(off+.35*own)/6.
    total=(track+fracture).masked_fill(level[None,None,None]>cap[None,:,None,None],1.e5)
    success=(miss<=.05)&(off<=1)&(own<=4)
    return dict(terminal=total,track=track,frac=fracture,late=late,miss=miss,off=off,own=own,success=success.float())


def choose(y):
    return terms(y)["terminal"].argmin(-1)


def valuation(out,expense,action):
    real=terms(out)
    pick=lambda v:v.gather(-1,action[...,None]).squeeze(-1)
    score={k:pick(v) for k,v in real.items()}
    work,wear,broken=expense.unbind(-1)
    probe=.004*(work/.005+wear/.007)+broken
    for label,v in (("work",work),("wear",wear),("broken",broken),("probe",probe)):
        score[label]=v[:,None].expand_as(action)
    score["total"]=score["terminal"]+score["probe"]
    score["oracle"]=real["terminal"].amin(-1)+score["probe"]
    score["global"]=score["oracle"].amin(-1,keepdim=True).expand_as(action)
    score["regret"]=score["total"]-score["global"]
    score["action_regret"]=score["total"]-score["oracle"]
    score["hit"]=(score["action_regret"]<=1.e-7).float()
    score["action"]=action
    score["amplitude"]=out.new_tensor([.026,.041,.058,.076])[action%4]
    return score


def executed(z,y):
    # Use no information from z until the choices have been made. Bound temporary storage.
    result=[]
    for i in range(0,len(y),128):
        a=choose(y[i:i+128])
        result.append(valuation(z["out"][i:i+128],z["cost"][i:i+128],a))
    return {k:torch.cat([r[k] for r in result]) for k in result[0]}
