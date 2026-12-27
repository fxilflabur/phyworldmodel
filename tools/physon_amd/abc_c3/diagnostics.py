"""Predeclared, non-rescuing sensitivity checks. No changes to the model or decision."""
import torch
import apparatus as sim
from trial import locked,read,RECORD,now,SEEDS
from perception import predict
from policy import JOINT,routes,requests
from live import online
from scoring import modules


@torch.no_grad()
def resolution(seed):
    locked()
    start=now()
    world,_,plan=modules(seed,read(RECORD/"lock.json")["weights"])
    panels={}
    for split in ("test","both"):
        a,b=[online(split,0,64,world,plan,steps=steps) for steps in (sim.STEPS,sim.STEPS*2)]
        for name in ("pair","action","estimate","signal","material","expense"):
            assert torch.equal(a[name],b[name])
        diff=(a["actual"]-b["actual"]).abs()
        result=dict(components=diff.mean((0,1)).tolist(),any_count=float((diff[...,2]>0).any(1).float().mean()),
                    worst=diff.amax((0,1)).tolist(),n=len(diff))
        if JOINT:
            import mission
            # Apply the original cost formula to the same selected command at both resolutions.
            def objective(o):
                g=mission.G
                t=o["actual"].reshape(64,g,1,4,4).expand(-1,-1,16,-1,-1)
                active=mission.terms(t)["terminal"]
                idx=torch.arange(g,device=t.device)
                return active[:,idx,idx,0]
            err=objective(b)-objective(a)
            result.update(absolute=float(err.abs().mean()),change=float(err.mean()),
                          p95=float(torch.quantile(err.abs(),.95)))
        panels[split]=result
    return dict(seed=seed,panels=panels,work_units=sum(d["n"]*2 for d in panels.values()),wall_s=now()-start)
