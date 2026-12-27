"""A4 frozen candidate scoring. All choices are made before any test outcomes are graded."""
import torch
import numpy as np
from analysis_shared import details
from trial import W,S,SEEDS,RECORD,save_rows,now,read,digest,locked,lock,inherited
from learning import Planner,predecessor,run_plan,setup,get,G
from objectives import GOALS,objective,goal_vectors
from experiment import ACTIONS,FOUR,fingerprints,target_file
from parent import EXPECTED

PANELS={"test":256,"place":64,"width":64,"low":64}
COMPARATORS=("a3","fixed","elastic","raw")
ARMS=COMPARATORS+("zero","four","open","roll","silent","swap","random")
MIX=(.25,.50,.75,1.)


def manifest():
    vals={k:v for r in details(RECORD,"a-fit") for k,v in r["weights"].items()}
    assert len(vals)==16 and all(digest(S/"models"/f)==h for f,h in vals.items())
    return vals


def trained(seed,label,files):
    path=S/"models"/f"{label}_{seed}.pt"
    assert digest(path)==files[path.name]
    m=Planner()
    m.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["state"])
    return m.eval().requires_grad_(False).cuda()


def tables(split,n):
    if split in ("test","low","place","width"):
        phases=("a-holdout",)
    else:phases=("a-prepare","a-parent")
    files={}
    for phase in phases:
        for q in details(RECORD,phase):
            if q["split"]==split:
                name=target_file(split,q["idx"],"data" if "nominal_s" in q else "parent")
                assert name not in files and q["sha"]==digest(name)
                files[name]=q["sha"]
    assert len(files)==2*(n//32)


def mean_cost(x,action):
    return float(x.gather(2,action[...,None]).mean())


def choose(z,seed,files):
    prior=predecessor(z,seed)
    book,truth=setup(z)
    net=trained(seed,"roll",files)
    raw=trained(seed,"raw",files)
    p,q,h,y=run_plan(net,book,check=True)
    blind=run_plan(raw,book,plain=True)[0]
    four=torch.tensor(FOUR,device=p.device)
    elastic=book["nominal"].argmin(-1)
    selections=dict(a3=prior,elastic=elastic,open=p.argmin(2),raw=blind.argmin(2),
                    four=four[p[:,:,four].argmin(2)],zero=prior*0)
    return book,truth,selections,(p,q,h,y)


@torch.no_grad()
def cal(seed):
    t=now();files=manifest()
    result={}
    for split,n in (("dev",64),("cal",128)):
        tables(split,n)
        z=get(split,n,seed,True)
        book,truth,picks,(p,q,_,_)=choose(z,seed,files)
        cost=truth[0]
        fixed=cost.reshape(n,2,G,-1).mean(0).argmin(-1)
        picks["fixed"]=fixed.repeat(n,1)
        probe=[mean_cost(cost,(p*(1.-w)+q*w).argmin(2)) for w in MIX]
        result[split]=dict(table={a:mean_cost(cost,u) for a,u in picks.items()},weights=probe,
                           fixed=fixed.tolist(),floor=float(cost.amin(2).mean()),old_floor=float(cost[:,:,FOUR].amin(2).mean()),
                           feasible=float((truth[1].amin(2)<=.25).float().mean()),
                           old_feasible=float((truth[1][:,:,FOUR].amin(2)<=.25).float().mean()))
    return dict(**result,work_units=192*2*G,wall_s=now()-t)


def calibration():
    rows=list(details(RECORD,"a-cal"))
    assert len(rows)==8
    summary={}
    for split in ("dev","cal"):
        data=[r[split] for r in rows]
        z={a:float(np.mean([x["table"][a] for x in data])) for a in data[0]["table"]}
        z.update({k:float(np.mean([x[k] for x in data])) for k in ("floor","old_floor","feasible","old_feasible")})
        z.update(weights=np.mean([x["weights"] for x in data],0).tolist())
        summary[split]=z
    assert all(q["cal"]["fixed"]==rows[0]["cal"]["fixed"] for q in rows)
    c=summary["cal"]
    return dict(control=min(COMPARATORS,key=c.get),mix=MIX[int(np.argmin(c["weights"]))],
                fixed=rows[0]["cal"]["fixed"],pilot=summary)


def freeze():
    assert inherited()==EXPECTED
    for phase in ("a-bench","a-size2","a-prepare","a-parent","a-learn","a-fit","a-cal"):
        rows=list(details(RECORD,phase))
        if phase=="a-bench":assert rows[1]["checked"]==rows[2]["checked"]==37 and rows[3]["exact"]
        if phase=="a-size2":assert all(x["exact"] for x in rows[0]["trials"])
        if phase=="a-learn":assert rows[0]["causal"]
    settings=dict(**calibration(),actions=ACTIONS,goals=GOALS,panels=PANELS,models=ARMS,rng=71150601,bootstrap=50000,
                  accelerator=fingerprints())
    print(settings["pilot"],settings["mix"],settings["control"])
    print("SEAL",lock(manifest(),settings))


@torch.no_grad()
def confirm(seed):
    cfg=locked();t=now()
    out=[];demo={};ctrl=cfg["mix"]
    for split,n in PANELS.items():
        tables(split,n)
        z=get(split,n,seed,True)
        book,truth,picks,(p,q,h,y)=choose(z,seed,read(RECORD/"lock.json")["weights"])
        for name,v in (("roll",q),("silent",h),("swap",y)):
            picks[name]=((1.-ctrl)*p+ctrl*v).argmin(2)
        route=torch.tensor(ACTIONS,device="cuda")
        assert all(torch.equal(route[picks[a],0],route[picks["open"],0]) for a in ("roll","silent","swap"))
        picks["fixed"]=torch.tensor(cfg["fixed"],device="cuda").repeat(n,1)
        picks["random"]=None
        cost,track,fail=truth
        floor=cost.amin(2);orig=cost[:,:,FOUR].amin(2)
        available=(track.amin(2)<=.25).float()
        old_available=(track[:,:,FOUR].amin(2)<=.25).float()
        impulse=z["cmd"][:,:,1]+z["cmd"][:,:,9]
        w=impulse[:,None].expand(-1,G,-1)
        extra=~(torch.arange(len(ACTIONS),device="cuda")[:,None]==torch.tensor(FOUR,device="cuda")).any(1)
        is_extra=extra.float()[None,None].expand_as(cost)
        mismatch=(torch.arange(len(ACTIONS),device="cuda")[None,None]!=picks["open"][:,:,None]).float()
        for arm,act in picks.items():
            def val(x):return x.mean(-1) if act is None else x.gather(2,act[...,None]).squeeze(-1)
            features=dict(total=val(cost),regret=val(cost)-floor,best=floor,old_best=orig,track=val(track),
                          collateral=val(fail),charge=val(cost)-val(track),hit=val((cost==floor[...,None]).float()),
                          achieved=val((track<=.25).float()),available=available,old_available=old_available,
                          impulse=val(w),expanded=val(is_extra),changed=val(mismatch),hold=val((w==0).float()))
            m={key:v.mean(1) for key,v in features.items()}
            m.update(light=features["total"][:,::2].mean(1),care=features["total"][:,1::2].mean(1))
            mat=torch.stack(list(m.values()),1).cpu().tolist()
            orders=act.tolist() if act is not None else [[]]*(n*2)
            for i,item in enumerate(mat):
                out.append(dict(arm=arm,case=i//2,origin=(19,32)[i%2],split=split,seed=seed,
                                order=".".join(map(str,orders[i])),**dict(zip(m,item))))
        if seed==101 and split in ("test","low","place"):
            demo[split]=dict(outcome=z["ref"][:2].tolist(),nominal=z["elastic"][:2].tolist(),ctrl=z["cmd"][:2].tolist(),
                measurement=z["read"][:2].tolist(),total=cost[:2].tolist(),track=track[:2].tolist(),
                damage=fail[:2].tolist(),actions={k:v[:2].tolist() for k,v in picks.items() if v is not None})
    return dict(**save_rows("confirm_"+str(seed),out),demo=demo,work_units=2*sum(PANELS.values())*G,wall_s=now()-t,causal=True)


if __name__=="__main__":freeze()
