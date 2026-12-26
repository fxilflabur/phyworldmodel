"""Independent draws, point estimators, and a single physically executable representative."""
from itertools import islice
import torch
import core32 as C
from belief import infer,measured_inputs,no_softening_inputs,predict_thresholds
from rollx import material_roll


def repeat_inputs(z,n):
    # These are independent admissible materials with a shared prefix, never padding.
    return {k:v.repeat((n,)+(1,)*(v.ndim-1)) for k,v in z.items()}


@torch.no_grad()
def trajectories(m,obs,drive,origin,post,seed,n,chunk,stop=256):
    assert n%chunk==0 and n in (4,16) and chunk in (1,4)
    b=len(obs["x"])
    draws=predict_thresholds(post,n,seed)
    nstep=stop-origin+1
    pfx=repeat_inputs(obs,chunk) if chunk>1 else obs
    plan=repeat_inputs(drive,chunk) if chunk>1 else drive
    out={"x":obs["x"].new_empty(n,b,nstep,C.N,2),
         "first":obs["first"].new_empty(n,b,C.E)}
    out["v"]=torch.empty_like(out["x"])
    peak=obs["x"].new_zeros(3)
    for i in range(0,n,chunk):
        crit=torch.cat(list(islice(draws,chunk)))
        y=material_roll(m,pfx,plan,origin,torch.full_like(crit,2.),crit,stop=stop)
        for key in out:
            out[key][i:i+chunk].copy_(y[key].view(chunk,b,*y[key].shape[1:]))
        peak=torch.maximum(peak,y["residual"])
        del y
    return out,peak


def point_trajectory(samples,n):
    # Lower median is the first time at least half of the members have cut the bond.
    first=samples["first"][:n].sort(dim=0).values[(n-1)//2]
    return dict(first=first,x=samples["x"][:n].mean(0),v=samples["v"][:n].mean(0))


def representative(samples):
    # Select one complete member, without access to any target or future observation.
    final=samples["x"][:,:,-1]
    error=(final-final.mean(0)).square().mean((2,3))
    choice=error.argmin(0)
    row=torch.arange(len(choice),device=final.device)
    return {key:a[choice,row] for key,a in samples.items()}


def prepared_inputs(m,observations,drive,origin,visible):
    public=measured_inputs(observations,visible)
    post=infer(m,public,origin)
    obs=public if visible else no_softening_inputs(public)
    return obs,post


@torch.no_grad()
def ensemble(m,observations,drive,origin,visible,seed,chunk):
    obs,post=prepared_inputs(m,observations,drive,origin,visible)
    mid=post.mid
    det=material_roll(m,obs,drive,origin,torch.full_like(mid,2.),mid)
    samples,peak=trajectories(m,obs,drive,origin,post,seed,16,chunk)
    predictions=dict(midpoint=det,draw1={k:v[0].clone() for k,v in samples.items()},
                     mean4=point_trajectory(samples,4),mean16=point_trajectory(samples,16),
                     member=representative(samples))
    # Only aggregate event counts are needed for probability metrics.
    frequency=(samples["first"]<=256).float().mean(0)
    assert all(torch.isfinite(v["x"]).all() and torch.isfinite(v["v"]).all() for v in predictions.values())
    return predictions,torch.maximum(peak,det["residual"]),post,frequency
