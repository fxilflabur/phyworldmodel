"""Predeclared, non-rescuing sensitivity checks. No changes to the model or decision."""
import torch
import apparatus as sim
from trial import locked,read,RECORD,now,SEEDS
from perception import predict
from policy import JOINT,routes,requests
from live import online
from scoring import modules


@torch.no_grad()
def twins(seed):
    import mission
    locked()
    n=64
    start=now()
    m=sim.Rig(8)
    good,bad=[sim.bank(m,*sim.specimens(m,"twins",0,n,twin=x)) for x in (True,False)]
    assert all(torch.equal(good[k],bad[k]) for k in ("read","geo","cost"))
    assert not good["cost"][:,:,2].any()
    assert torch.equal(good["param"][...,0],bad["param"][...,0])
    gap=(good["param"][...,1]-bad["param"][...,1]).abs().mean(-1)
    assert gap.min()>.3
    task=mission.requests("cuda")
    weights=read(RECORD/"lock.json")["weights"]
    stats=[]
    contrast=(good["out"]-bad["out"]).abs()
    true=[mission.terms(z["out"])["terminal"] for z in (good,bad)]
    optimal=[v.argmin(-1) for v in true]
    for s in SEEDS:
        world,_,net=modules(s,weights)
        p,y,h=predict(world,good["geo"],8,good["read"])
        # Strict equality of controller inputs makes the actions identical. Also reexecute the policy.
        q,v,j=predict(world,bad["geo"],8,bad["read"])
        assert torch.equal(p,q) and torch.equal(y,v)
        _,_,path=routes(net,good["geo"],task,h)
        assert torch.equal(path,routes(net,bad["geo"],task,j)[2])
        a=mission.choose(y)
        assert torch.equal(a,mission.choose(v))
        row=torch.arange(n,device=m.device)[:,None]
        goal=torch.arange(len(task),device=m.device)[None]
        decided=a[row,goal,path]
        changes=optimal[0][row,goal,path]!=optimal[1][row,goal,path]
        score=[r[row,goal,path] for r in true]
        hold=[x.gather(2,decided[...,None]).squeeze(2) for x in score]
        bottom=.5*(score[0]+score[1]).amin(2)-.5*(score[0].amin(2)+score[1].amin(2))
        stats.append(dict(seed=s,choice_change=float(changes.float().mean()),oracle_gap=float(bottom.mean()),
                          hidden_effect=float((hold[0]-hold[1]).abs().mean()),
                          critical_bound=float(.5*gap[row,path].mean())))
    return dict(pairs=n,identical_input=True,identical_action=True,
                gap=float(gap.mean()),late=float(contrast[...,1].mean()),fractures=float(contrast[...,2].sum(-1).mean()),
                paths=stats,work_units=n*37*16*2,wall_s=now()-start)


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
