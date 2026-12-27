"""A: score matched histories. Each physical baseline runs only once per source."""
from collections import defaultdict
import numpy as np
import torch
import mechanics as M
from trial import (now,locked,STEPS,SEEDS,read,digest,prior,RECORD,S,save_rows,lock,utc)
from intervene import ACTIONS,BACKGROUNDS,GRID,fixture,response,analytic,compare
from variant import candidate,accelerate,fingerprints
from analysis_shared import details

PANELS=[("test",64*j) for j in range(4)]+[(k,0) for k in ("low","place","width")]
SELECTION={"field":"fit03","clamp":"fit02"}


def select():
    values=defaultdict(list)
    import csv,gzip
    for j in range(4):
        rec=read(RECORD/"a-grid"/f"grid_{j}.json")["result"]
        p=RECORD/"tables"/rec["table"]
        assert digest(p)==rec["sha"]
        with gzip.open(p,"rt") as f:
            for row in csv.DictReader(f):
                values[row["bg"],row["arm"]].append(float(row["response"]))
    for key,items in values.items():assert len(items)==128
    for bg in BACKGROUNDS:
        arm=min((x for x in GRID if x!="none"),key=lambda k:np.mean(values[bg,k]))
        assert arm==SELECTION[bg]
    return {bg:{k:float(np.mean(values[bg,k])) for k in GRID} for bg in BACKGROUNDS}


def models(seeds):
    weights={}
    for s in seeds:
        phase="a-fitdev" if s<103 else "a-fit"
        fit=read(RECORD/phase/f"fit_{s}.json")["result"]
        for p,h in fit["weights"].items():
            assert digest(S/"models"/p)==h
            weights[p]=h
    assert len(weights)==2*len(seeds)
    return weights


def settings():
    test=read(RECORD/"a-fast/fast_101.json")["result"]
    assert test["accelerator"]==fingerprints() and all(s["exact"] for s in test["trials"])
    assert test["cut"]["trained_gap"]==test["cut"]["ref_gap"]==0.
    return dict(accelerator=fingerprints(),enabled=test["enabled"],grid=select(),selected=SELECTION,
                batch=64,bootstrap=50000,rng=41190238,first=STEPS,panels=PANELS)


def freeze():
    for phase in ("a-fitdev","a-fit","a-dev"):
        assert list(details(RECORD,phase))
    cfg=settings()
    print("SEAL",lock(models(SEEDS),cfg))


def trace(data):
    return {k:[float(data[k+str(j+1)].mean()) for j in range(32)] for k in ("amp","err","mag")}


@torch.no_grad()
def score(job,dev=False):
    m=M.mesh()
    if dev:
        cfg=settings()
        seeds=SEEDS[:2]
        split,offset="dev",0
        assert job<4
    else:
        cfg=locked()
        assert cfg["accelerator"]==fingerprints()
        seeds=SEEDS
        assert models(seeds)==read(RECORD/"lock.json")["weights"]
        split,offset=PANELS[job//4]
    at=STEPS[job%2]
    bg=BACKGROUNDS[(job//2)%2]
    n=64
    start=now()
    obs,u,c,p,t,r=M.make(m,split,offset,n,at)
    fixture(m,p)
    plan={a:M.drive(m,c,p,at,a,bg=="clamp") for a in ACTIONS}
    ref={a:M.advance_ref(m,c,r,t,128,plan[a]) for a in ACTIONS}
    vel=(obs["x"][:,-1]-obs["x"][:,-2])/.12
    public=dict(x=obs["x"][:,-1],v=vel,k=at,first=obs["first"],damage=obs["damage"][:,-1].float())
    metrics=[];forks=[];curves=[];costs=[]
    prep=now()-start
    maxres=max(float(y["residual"].max()) for y in ref.values())
    def collect(name,seed,outputs,wall):
        nonlocal maxres
        meta=dict(arm=name,seed=seed,offset=offset,origin=at//4,split=split,bg=bg)
        tic=now()
        for a in ACTIONS:
            y=outputs[a]
            score=compare(m,p,at,ref[a],y,obs["first"])
            maxres=max(maxres,float(y["residual"].max()))
            metrics.extend(M.export(score,action=a,**meta))
        res=response(p,ref,outputs,curve=True)
        curves.append(dict(arm=name,seed=seed,**trace(res)))
        selected={k:v for k,v in res.items() if not any(k.endswith(str(i)) for i in range(10))}
        selected["swapped"]=response(p,ref,outputs,reverse=True)["response"]
        forks.extend(M.export(selected,**meta))
        costs.append(dict(arm=name,seed=seed,n=4*n,wall_s=wall,score_s=now()-tic))
    for name,grid in (("none","none"),("fixed","fixed"),("cal",SELECTION[bg])):
        before=now()
        outputs={a:analytic(m,c,plan[a],public,GRID[grid]) for a in ACTIONS}
        collect(name,0,outputs,now()-before)
        del outputs
    for seed in seeds:
        base,limits=prior(m,seed)
        arms=["base","masked","act"]
        shift=(job+seed)%3
        for name in arms[shift:]+arms[:shift]:
            model=base if name=="base" else candidate(base,seed,name)
            if cfg["enabled"]:model=accelerate(model)
            before=now()
            snapshot=M.observe(m,model,obs,u,at)
            outputs={a:M.rollout(m,c,plan[a],snapshot,model,limits[at],access=name) for a in ACTIONS}
            collect(name,seed,outputs,now()-before)
            del outputs,snapshot,model
        print(job,split,offset,at,bg,seed,len(metrics),round(now()-start,2),flush=True)
    prefix=("dev" if dev else "confirm")+f"_{job}"
    return dict(**save_rows(prefix,metrics),fork=save_rows(prefix+"_fork",forks),curves=curves,
                timings=costs,physics=maxres,violations=0,work_units=len(metrics),reference_units=4*n,
                origin=at//4,bg=bg,offset=offset,split=split,prep=prep,wall_s=now()-start)


@torch.no_grad()
def demo(seed):
    """Replay a fixed development plate, not a confirmation case. No weights or labels in Git."""
    m=M.mesh()
    cfg=locked()
    net,limits=prior(m,seed)
    at=76
    obs,u,c,p,t,r=M.make(m,"dev",0,64,at)
    fixture(m,p)
    model=candidate(net,seed,"act")
    if cfg["enabled"]:model=accelerate(model)
    z=M.observe(m,model,obs,u,at)
    data={"ref0":m.ref.cpu().numpy(),"src":m.s.cpu().numpy(),"dst":m.d.cpu().numpy()}
    chosen=2
    for a in ACTIONS:
        h=M.drive(m,c,p,at,a,True)
        ref=M.advance_ref(m,c,r,t,128,h)
        y=M.rollout(m,c,h,z,model,limits[at],access="act")
        other=M.rollout(m,c,h,z,model,limits[at],access="act",checkpoint=(12,51))
        M.equal(y,other,("x","v","first","damage","haz"))
        for key,engine in (("truth",ref),("act",y)):
            data[key+"_"+a+"_x"]=engine["x"][chosen,::4].cpu().numpy()
            data[key+"_"+a+"_first"]=engine["first"][chosen].cpu().numpy()
        data[a+"_patch"]=h["patch"][chosen,:,0].cpu().numpy()
    f=S/"stats"/"fourway.npz"
    with f.open("xb") as zf:np.savez_compressed(zf,**data)
    return dict(stage="demo",seed=seed,dev_source=chosen,sha=digest(f),frames=33,arms=ACTIONS,
                checkpoint=[12,51],reference_units=4*64,work_units=8*64)


if __name__=="__main__":freeze()
