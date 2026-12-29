"""Four unmerged hypotheses with common optical windows and a finite observation cutoff."""
import torch
from setup26 import motion
from features26 import posterior,diagnostics
from refine26 import reevaluate
from transformer26 import corrected
from matter16 import specimen
from state26 import integrate
from fit26 import load

PRIOR=(.15,.45,.20,.20)
GRID=(0.,4.,8.,16.,32.,64.,128.,256.,512.,1024.)


def modules(app,second,weights=None):
    a=load(app.seed,app.device,weights["first"] if weights else None)
    b=load(app.seed,app.device,weights["next"] if weights else None,True) if second else None
    return a,b,motion(app)


def hypotheses(z,corrected_z):
    def make(gain,threshold):
        event=corrected_z["prob"]
        mu=torch.lerp(z["material"],corrected_z["material"],gain).clamp(0.,1.)
        return dict(corrected_z,material=mu,absent=event>=threshold)
    return (z,make(1.,.45),make(.72,.65),make(1.2,.28))


def likelihood(m,p,paths,data):
    """Evaluate a robust misfit against the same pixels for all four candidates."""
    features=data["features"][:,:m.bound]
    observation=features[...,:3].transpose(1,2)/160.
    conf=features[...,3].transpose(1,2)
    mass=conf.sum((1,2))
    errors=[]
    for x in paths:
        dx=specimen(x[:,:,:m.bound]-paths[0][:,:,:m.bound],m.axes(p))
        r2=((dx-observation)/.0015).square().sum(-1)
        errors.append((torch.log1p(r2)*conf).sum((1,2))/mass.clamp_min(1.))
    return torch.stack(errors,1),mass


def probabilities(loss,mass,temperature):
    if not 0.<=temperature<=2048.:
        raise ValueError("Temperature outside calibration range")
    prior=loss.new_tensor(PRIOR)
    scores=prior.log()[None]-temperature*(loss-loss.amin(1,keepdim=True))
    missing=loss.new_tensor([1.,0.,0.,0.])
    return torch.where((mass>=1.)[:,None],scores.softmax(1),missing[None])


@torch.no_grad()
def forecast(app,shown,models,temperature,paired=True,show=False,prior=None):
    m,rig,p,packets,g,cam,q,images=shown
    a,b,recovery=models
    if prior is None:
        prior=posterior(app,shown,paired)
    est,w,data,signal=prior
    if b is None:
        new=corrected(a,m,diagnostics(app,shown,prior))
        intermediate=None
    else:
        first=reevaluate(app,shown,prior,a)
        new=corrected(b,m,diagnostics(app,shown,first))
        intermediate=first[0]
    bank=[]
    positions=[]
    prefix=[]
    for i,z in enumerate(hypotheses(est,new)):
        s,history,early=integrate(app,g,cam,q,z,images,recovery,w if i==0 else None,show)
        bank.append(s)
        positions.append(history)
        prefix.append(early)
    costs,mass=likelihood(g,q,positions,data)
    weights=probabilities(costs,mass,temperature)
    assert torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(1),torch.ones_like(mass))
    return dict(bank=bank,weights=weights,costs=costs,mass=mass,intermediate=intermediate,prefix=prefix)
