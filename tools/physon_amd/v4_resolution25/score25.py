"""Paired, per-specimen metrics. The reference is accessed only here and in data generation."""
import torch
from memory22 import suffix, drive
from transfer25 import fork, stored


def run(g,w,controls):
    loaded = suffix(g,fork(w),controls)
    free = suffix(g,fork(w),{})
    for a in (loaded, free):
        if not torch.equal(a["anchor"],w.first):
            raise RuntimeError("branch changed starting topology")
    return loaded,free


def actions(g,p):
    return {k:g.interpolate(v) for k,v in drive(g.old,p).items()}


def breaks(g,y,ref):
    valid = g.old.b < g.old.bound
    u,v = [g.collapse(q["first"])[:,valid] for q in (y,ref)]
    old = (u>0)&(u<=80)
    old_ref = (v>0)&(v<=80)
    new = (u>80)&(u<=160)
    new_ref = (v>80)&(v<=160)
    return dict(old=old.sum(1),old_ref=old_ref.sum(1),old_match=(old&old_ref).sum(1),
                new=new.sum(1),new_ref=new_ref.sum(1),new_match=(new&new_ref).sum(1),
                time_match=(new&new_ref&((u-v).abs()<=4)).sum(1),
                late=((new&new_ref)&(u>v+4)).sum(1),early=((new&new_ref)&(v>u+4)).sum(1))


def score(g,prior,ledger,z,ref0,trials,targets):
    b,c = g.old.bound,g.bound
    y,f = trials
    ref,free = targets
    dx = y["x"][:,:,:b]-ref["x"][:,:,:b]
    df = f["x"][:,:,:b]-free["x"][:,:,:b]
    dist = dx.norm(dim=-1).mean(-1)
    relative = lambda a:(a.abs()/prior.kin().clamp_min(1.))
    middle = (y["x"][:,:,b:c]-ref["x"][:,:,b:c]).norm(dim=-1).mean((1,2))
    vel = (y["v"][:,:,:b]-ref["v"][:,:,:b]).norm(dim=-1).mean((1,2))
    err = (z.x[:,:b]-ref0.x[:,:b]).norm(dim=-1).mean(1)
    cerr = (prior.x[:,:b]-ref0.x[:,:b]).norm(dim=-1).mean(1)
    item = dict(position=dist.mean(1),last=dist[:,-1],pre=dist[:,:8].mean(1),post=dist[:,8:].mean(1),
                velocity=vel,middle=middle,free=df.norm(dim=-1).mean((1,2)),
                response=(dx-df).norm(dim=-1).mean((1,2)),switch=err,source=cerr,
                energy=relative((y["energy"]-ref["energy"]).abs().mean(1)),
                free_energy=relative((f["energy"]-free["energy"]).abs().mean(1)),
                switched_k=relative(z.kin()-ref0.kin()),source_k=prior.kin(),
                work=(y["work"]-ref["work"]).abs(),input_k=y["jumps"][:,:,2].sum(1),
                impulse=(y["impulse"]-ref["impulse"]).abs(),
                old_mid=(~z.live[:,g.parts]&~z.live[:,g.old.e:]).sum(1),
                **breaks(g,y,ref))
    if ledger is not None:
        item.update(ledger)
        item["proxy"] = relative(ledger["spring"]+ledger["contact"])
        item["proxy_signed"] = ledger["spring"]+ledger["contact"]
    else:
        # E has no switch. These columns are deliberately absent in the exported table.
        pass
    errmax = max(float(a["residual"].max()) for a in (y,f,ref,free))
    faults = sum(int(a["violations"].sum()) for a in (y,f,ref,free))
    if faults or errmax>2.e-5 or not torch.stack([a.isfinite().all() for a in item.values()]).all():
        raise RuntimeError("non-finite metrics or rejected physics")
    return item,errmax
