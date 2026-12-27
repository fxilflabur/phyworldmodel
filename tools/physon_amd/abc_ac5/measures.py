"""Only independent physical tables grade the selected programs."""
import numpy as np,torch
from choice import selections,networks,BASE,MORE,KEY,JOINT,PANELS
from planner import load_plan,load_data
from goals import objective,queries,G,GOALS
from trial import RECORD,SEEDS,now,read,digest,save_rows,locked,LINE
from analysis_shared import details
from branches import ACTIONS,KEYS
from evidence import BATCH


def diagnostics(branches,weight):
    # Position, velocity and link scores use identical candidate actions per material.
    tables={k:x["errors"] for k,x in branches.items()}
    result={}
    for name,values in tables.items():
        groups={}
        for j in range(len(KEYS)):
            t=slice(3*j,3*j+3)
            groups[KEYS[j]]={k:(x[:,t].sum(1) if k in ("tp","fp","fn") else x[:,t].mean(1)) for k,x in values.items() if x.ndim>1}
        result[name]=groups
    return result


def collect(split,n,seed,data,model,cfg,dry=False):
    tic=now()
    # true state labels and evaluator-only metrics are inaccessible to the decision.
    bank={name:{k:v[k] for k in ("y","scene","pre","reading")} for name,v in data["branches"].items()}
    public=dict(branches=bank)
    if JOINT:public.update(reader=data["reader"])
    a,used,w,special=selections(model,public,seed,cfg,verify=dry or seed==101)
    assert set(a)==set(BASE+MORE if JOINT else BASE)-{"random"}
    y=data["actual"];raw=objective(y,queries(y.device))
    cost=raw["total"]
    floor=cost.amin(2)
    valid=raw["success"].amax(2)
    old=cost[:,:,:12].amin(-1)
    hold=cost[:,:,12:].amin(-1)
    def get(t,ids):return t.mean(-1) if ids is None else t.gather(-1,ids[...,None]).squeeze(-1)
    extra={k:get(cost,v) for k,v in special.items()}
    changed=a["joint_open"] if JOINT else a["open"]
    a["random"]=None
    rows=[];overview={}
    for arm,ids in a.items():
        selected={k:get(t,ids) for k,t in raw.items()}
        visible=selected["total"]
        new=torch.arange(18,device="cuda")[None,None].expand_as(cost)
        selected.update(best=floor,regret=visible-floor,hit=(get((cost==floor[...,None]).float(),ids)),
                        feasible=valid,old_best=old,hold_best=hold,unseen=get((new>=12).float(),ids),
                        change=get((new!=changed[...,None]).float(),ids),
                        first_change=get(((new//3)!=(changed[...,None]//3)).float(),ids))
        # Matched comparisons using the six novel actions only and the twelve training actions only.
        measures={k:t.mean(1) for k,t in selected.items()}
        for i in range(5):measures["target"+str(i)]=visible[:,4*i:4*i+4].mean(1)
        measures["sensitive"]=visible[:,1::2].mean(1)
        measures["light"]=visible[:,::2].mean(1)
        if arm==KEY:
            for k,t in extra.items():measures[k]=t.mean(1)
        else:
            for k in extra:measures[k]=torch.zeros_like(measures["total"])
        order=ids.cpu().tolist() if ids is not None else [[]]*(n*2)
        values=torch.stack(list(measures.values()),1).cpu().tolist()
        overview[arm]=float(measures["total"].mean())
        for i,record in enumerate(values):
            rows.append(dict(arm=arm,split=split,seed=seed,case=i//2,variant=i%2,
                             actions=".".join(map(str,order[i])),**dict(zip(measures,record))))
    detail=[]
    q=diagnostics(data["branches"],w)
    for name,groups in q.items():
        for action,metric in groups.items():
            mat=torch.stack(list(metric.values()),1).cpu().tolist()
            for i,vals in enumerate(mat):
                detail.append(dict(arm=name,split=split,seed=seed,case=i//2,variant=i%2,action=action,
                                   **dict(zip(metric,vals))))
    sample={}
    if seed==101 and split in ("test","both","notch","width"):
        sample=dict(actual=y[:2].tolist(),truth_cost=cost[:2].tolist(),readout=used[:2,:,[0,1]].tolist(),
                    order={k:v[:2].tolist() for k,v in a.items() if v is not None},
                    predictions={k:v["y"][:2].tolist() for k,v in bank.items()},
                    probability=w[:2].tolist() if JOINT else [],load=data["amp"][:2].tolist(),
                    prior_damage=data["initial_damage"][:2].tolist())
    return rows,detail,sample,dict(wall_s=now()-tic,cost=overview,rows=len(rows))


@torch.no_grad()
def run(seed,dry=False):
    t=now()
    if dry:
        from choice import calibration
        cfg=calibration()
        panels=dict(sweep=32);phase=LINE+"-stable"
    else:
        cfg=locked();panels=PANELS;phase=LINE+"-holdout"
    model=load_plan(seed,networks())
    data=[];effects=[];cases={};log={}
    for split,n in panels.items():
        if dry:
            from scene import file
            assert seed==101
            cached=file("sweep",0)
            receipt=next(t for t in details(RECORD,phase) if t.get("split")=="sweep")
            assert digest(cached)==receipt["sha"]
            stored=torch.load(cached,weights_only=True,map_location="cuda")
            sample=stored["results"][0]
            assert seed==sample["seed"]
            db=dict(actual=stored["actual"],amp=stored["amp"],initial_damage=stored["initial_damage"],**sample)
        else:
            db=load_data(split,n,seed,phase)
        rows,detail,example,info=collect(split,n,seed,db,model,cfg,dry)
        data.extend(rows);effects.extend(detail);log[split]=info
        if example:cases[split]=example
        print(seed,split,round(info["wall_s"],3),round(info["cost"][KEY],6),flush=True)
    tag="dry" if dry else "confirm"
    return dict(**save_rows(tag+"_"+str(seed),data),fork=save_rows("world_"+tag+"_"+str(seed),effects),
                demo=cases,statistics=log,wall_s=now()-t,work_units=sum(panels.values())*2*G,checked=True)
