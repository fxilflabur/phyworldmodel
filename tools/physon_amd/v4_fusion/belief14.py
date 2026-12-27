"""Image likelihood tokens over four counterfactual worlds, with permutation-equivariant inference."""
import torch
from torch import nn
from observer13 import CausalBlock,predict
from volume13 import DATES,STEPS,hypotheses,expand
from rig13 import raster,WIDTH

CHANNELS=10
BANK=4


def bright(frame):
    b=len(frame.rgb)
    # Select only measured image samples. A deterministic tie break uses the spatial pixel index.
    strength=frame.rgb.amax(-1).flatten(2).int()
    k=torch.arange(WIDTH**2,device=strength.device,dtype=torch.int32)
    ix=torch.topk(strength*65536+k,1024,dim=-1,sorted=False).indices
    color=frame.rgb.view(b,3,-1,3).gather(2,ix[...,None].expand(-1,-1,-1,3)).float()
    z=frame.z.int().view(b,3,-1).gather(2,ix)
    return ix,color,z


def cost_frame(rig,frame,positions,paired):
    # 'paired' shares only a forward model, never measurements or posteriors, between siblings.
    ix,rgb,depth=bright(frame)
    pred=raster(rig,positions,frame.step)
    n=len(ix)
    if paired:
        assert len(positions)==n and n%4==0
    else:
        assert len(positions)==n*4
    b=torch.arange(n,device=ix.device)
    if paired:
        b=b//4
    idx=b[:,None]*4+torch.arange(4,device=ix.device)[None]
    view=torch.arange(3,device=ix.device)
    where=(idx[:,:,None,None],view[None,None,:,None],ix[:,None])
    pr=pred.rgb.view(len(positions),3,-1,3)[where].float()
    dz=pred.z.view(len(positions),3,-1)[where]
    strength=rgb.amax(-1)
    lit=(strength>44).float()[:,None]
    depth_ok=lit*(depth[:,None]>0)
    scale=lit.sum(-1).clamp_min(1)
    cnt=depth_ok.sum(-1).clamp_min(1)
    optical=((pr-rgb[:,None])/22.).abs().mean(-1)
    distance=(dz-depth[:,None]).abs().float()/32.
    def avg(v):
        return (lit*v).sum(-1)/scale
    def rng(v):
        return (depth_ok*v).sum(-1)/cnt
    return torch.stack((avg(optical.clamp_max(3)),avg(optical.clamp_max(1).square()),
                       avg(optical.clamp_max(4).square()),avg(optical>.9),avg(optical>2.),
                       rng(distance.clamp_max(3)),rng(distance.clamp_max(1.5).square()),
                       rng(distance>1.),rng(distance>3.),rng(dz==0)),-1)


class Evidence(nn.Module):
    """Within-view discrepancies, temporal support, and comparison across possible worlds."""
    def __init__(self):
        super().__init__()
        self.lift=nn.Linear(CHANNELS*3,32)
        self.view=CausalBlock(32)
        self.clock=nn.Parameter(torch.randn(1,8,32)*.05)
        self.time=nn.Sequential(CausalBlock(32),CausalBlock(32))
        self.world=CausalBlock(32)
        self.read=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,1))

    def forward(self,history):
        # No position embedding for candidate order or sensor order.
        b,t,h,k,c=history.shape
        dx=history-history.mean(2,keepdim=True)
        rel=dx/(dx.square().mean(2,keepdim=True)+.000015).sqrt()
        tokens=torch.cat((history,rel,20.*dx),-1).clamp(-8,8)
        z=self.view(self.lift(tokens.reshape(b*t*h,k,-1)),False).mean(1)
        z=z.view(b,t,h,32).transpose(1,2).reshape(b*h,t,32)
        v=self.time(z+self.clock[:,:t])
        a=v.view(b,h,t,32).transpose(1,2).reshape(b*t,h,32)
        return self.read(self.world(a,False)).float().view(b,t,h)


def logits_from_cost(history):
    # Analytic control uses exactly the same color and range discrepancies.
    loss=history[...,0]+.5*history[...,5]
    return -20.*loss.mean(-1).cumsum(1)


def evidence(rig,world,packets,paired,model=None,temperature=1.):
    if tuple(z.step for z in packets)!=DATES:
        raise ValueError("Eight ordered image triples expected")
    evidence=[]
    updates=[]
    analytic=[]
    for frame in packets:
        k=frame.step
        frame.check(len(world["x"]) if paired else len(world["x"])//4,rig.device)
        a=cost_frame(rig,frame,world["x"][:,k//4],paired)
        # Before any hypothesis has contact, materials cannot produce an observable response.
        hit=world["hit"].view(-1,4).amin(1)
        if paired:
            hit=hit.repeat_interleave(4)
        probe=(hit<=k)&frame.rgb.amax((1,2,3,4)).gt(44)
        evidence.append(torch.where(probe[:,None,None,None],a,torch.zeros_like(a)))
        tape=torch.stack(evidence,1)
        analytic.append(logits_from_cost(tape)[:,-1])
        if model is not None:
            updates.append(model(tape)[:,-1]/temperature)
    x=dict(tokens=tape,explicit=torch.stack(analytic,1))
    if model is not None:
        x["learned"]=torch.stack(updates,1)
    return x


def pick(out,choice,paired):
    index=torch.arange(len(choice),device=choice.device)
    if paired:
        index=index//4
    select=index*BANK+choice
    return {k:out[k][select] for k in ("x","v","first","hit","impulse","energy","overlap","contact",
                                                      "correction","work","jumps")}


@torch.no_grad()
def bank(rig,net,public,packets,model,temperature,observer=None):
    # With known launch all hypotheses see identical public initial conditions. The 4 sibling
    # camera histories may reuse their four forward trajectories, but not each other's pixels.
    # With unknown launch each history needs independent observer updates for every hypothesis.
    paired=observer is None
    batch=len(packets[0].rgb)
    if paired:
        assert batch==len(public["x"])*4
    else:
        assert batch==len(public["x"])
    initial=hypotheses(rig.mesh,public)
    out=predict(rig,net,observer,initial,packets,"open" if paired else "multi",1 if paired else 4)
    # Prediction is independent within each hypothesis. Only images through the current step
    # and its causal state may be used in a posterior; the selected hypothesis is fixed at 96.
    scores=evidence(rig,out,packets,paired,model,temperature)
    return out,scores
