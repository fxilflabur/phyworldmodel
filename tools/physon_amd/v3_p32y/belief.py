"""Causal material intervals for the P0 law. No simulator identity or future tensors."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class Belief:
    lo: torch.Tensor
    hi: torch.Tensor
    measured: torch.Tensor
    center: torch.Tensor
    center_sd: torch.Tensor
    time: int

    @property
    def mid(self):
        return (self.lo+self.hi)*.5

    @property
    def sigma(self):
        return (self.hi-self.lo)/(12.**.5)


def measured_inputs(prefix,use_damage=True):
    keys=("x","first","damage") if use_damage else ("x","first")
    return {k:prefix[k] for k in keys}


@torch.no_grad()
def infer(m,observed,at):
    """Estimate the current scene's critical-stretch distribution using only past snapshots.

    P0 creates independent uniform per-bond thresholds around an unknown shared
    center. Given an observed loading prefix, censored stretches and measured
    damage induce a likelihood on that center. Within-scene intervals use the
    posterior mean center (empirical Bayes plug-in), not a learned material tag.
    """
    visible="damage" in observed
    assert set(observed)==({"x","first","damage"} if visible else {"x","first"})
    first=observed["first"]
    x=observed["x"]
    b,l,n,_=x.shape
    assert l==at//4+1 and at%4==0 and not ((first>at)&(first!=257)).any()
    active=first>at
    broken=(first>0)&~active
    # Linear interpolation between two already observed frames. No future difference.
    st=m.geometry(x.reshape(b*l,n,2))[0].view(b,l,-1)
    alpha=torch.arange(4,device=x.device)*.25
    interp=st[:,:-1,:,None]+torch.diff(st,dim=1)[...,None]*alpha
    interp=interp.permute(0,2,1,3).reshape(b,m.e,at).contiguous()
    del st
    live_time=torch.arange(at,device=x.device)[None,None,:]<first[...,None]
    high=interp.masked_fill(~live_time,0.).amax(-1).clamp_min(0.)
    del live_time
    measured=torch.zeros_like(active)
    estimated=torch.zeros_like(high)
    if visible:
        assert observed["damage"].shape[1]==l
        d=observed["damage"][:,-1].float()
        measured=active&(d>1.e-6)
        # Solve 0.075 sum_j relu(st_j - 0.55 c) = measured cumulative damage.
        # Only measured edges need the inverse. Slice once, then stay on the GPU.
        indices=measured.flatten().nonzero().flatten()
        block=interp.view(-1,at).index_select(0,indices)
        tgt=d.flatten()[indices]/.075
        low=torch.full_like(tgt,.040)
        up=torch.full_like(tgt,.11)
        for _ in range(16):
            pivot=(low+up)*.5
            too_much=(block-.55*pivot[:,None]).clamp_min(0.).sum(1)>tgt
            low,up=torch.where(too_much,pivot,low),torch.where(too_much,up,pivot)
        estimated.view(-1).scatter_(0,indices,.5*(low+up))
    del interp
    floor=high/.55 if visible else high
    # L_i is a probability mass for the measured interval or a one-sided censored event.
    # A small contamination floor prevents an interpolation error from vetoing all centers.
    tol=.00050
    lower=torch.where(measured,estimated-tol,torch.where(active,floor,0.))
    upper=torch.where(measured,estimated+tol,torch.where(broken,high,1.))
    q=torch.linspace(.095*.66,.095*.85,65,device=x.device)
    scores=[]
    for part in q.split(8):
        a=part[:,None,None]*.75
        c=part[:,None,None]*1.25
        mass=(torch.minimum(upper[None],c)-torch.maximum(lower[None],a))/(c-a)
        scores.append(mass.clamp(1.e-6,1.).log().double().sum(-1))
    prob=torch.cat(scores,0).T.softmax(1)
    center=(prob*q).sum(1,keepdim=True)
    sd=(prob*(q-center).square()).sum(1,keepdim=True).sqrt()
    center=center.float()
    a,c=.75*center,1.25*center
    lo=torch.minimum(torch.maximum(floor,a),c)
    hi=c.expand_as(lo)
    # Damage is measured with finite precision, so retain +/- 0.0005 on observed edges.
    lo=torch.where(measured,(estimated-tol).clamp_min(.04),lo)
    hi=torch.where(measured,(estimated+tol).clamp_max(.11),hi)
    # Broken keys never act. These finite values are not used in metrics or forces.
    lo=torch.where(active,lo,a)
    hi=torch.where(active,hi,c)
    assert (hi>=lo).all() and torch.isfinite(center).all()
    return Belief(lo,hi,measured,center,sd.float(),at)


def predict_thresholds(belief,count,seed):
    """Nested, shifted stratification. 1, 4 and 16 samples use the same initial draw."""
    assert count in (1,4,16)
    order=[0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15]
    lo=belief.lo
    shift=torch.rand(lo.shape,device=lo.device,generator=torch.Generator(device=lo.device).manual_seed(seed))
    for i in order[:count]:
        yield lo+((shift+i/16.)%1.)*(belief.hi-lo)


def no_softening_inputs(prefix):
    # Under the P0 bound, surviving damage cannot itself cause failure by step 256.
    # Fill the hidden channel with a constant rather than loading any measured damage.
    x=prefix["x"]
    first=prefix["first"]
    frames=torch.arange(x.shape[1],device=x.device)*4
    return dict(x=x,first=first,damage=(first[:,None,:]<=frames[None,:,None]).float())
