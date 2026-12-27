"""Descriptive decomposition only. The predeclared decisions stay in decision.py."""
import argparse,json
from pathlib import Path
import numpy as np
from analysis_shared import records,load,grid,crossed
LINE="j"
HERE=Path(__file__).resolve().parents[3]/"results"/"abc_ac5"
R=HERE/"records"
OUTPUT=HERE.with_name(HERE.name+"_delivery")/"effects.json"


def effects():
    cfg=load(R/"lock.json")["settings"]
    sizes={"test":256,"place":128,"low":64} if LINE=="b" else cfg["panels"]
    rows=list(records(R,LINE+"-confirm"))
    extra={}
    for split,n in sizes.items():
        subset=[row for row in rows if row["split"]==split]
        groups={tag:[row for row in subset if row["arm"]==tag] for tag in cfg["models"]}
        def test(x,baseline=None):
            q=crossed(x,seed=cfg["rng"]+11) if split in ("test","both") else dict(delta=float(x.mean()))
            if baseline is not None and baseline.mean()>0:q.update(relative=float(x.mean()/baseline.mean()))
            return q
        why={}
        def q(tag,key="total"):return grid(groups[tag],key,n,2)
        active=cfg["selected"];base=q(active);floor=q(active,"best")
        for tag in ("direct","open","muted","prior","swap","reset","fixed")+(("prior_mix","roll","explicit","joint_open","joint_muted","flip","classify","strong","weak") if LINE=="j" else ()):
            y=q(tag);why[tag]=test(base-y,y)
        for key in ("damage","track","success","fraction","side"):
            y=q("direct",key);why["direct_"+key]=test(q(active,key)-y,y)
        why["seen_min"]=test(floor-q(active,"old_best"),q(active,"old_best"))
        why["new_actions"]=test(q(active,"held")-q(active,"held_direct"),q(active,"held_direct"))
        why["gain_from_selection"]=float((q(active,"old_best")-floor).mean())
        why["by_goal"]=[]
        for j in range(5):
            curr=q(active,"target"+str(j))
            raw=q("direct","target"+str(j))
            why["by_goal"].append({"model":float(curr.mean()),"direct":float(raw.mean()),"delta":float((curr-raw).mean())})
        if LINE=="j":
            y=q("roll")
            why["extra_over_roll"]=dict(lower=int((base.mean(1)<y.mean(1)).sum()),higher=int((base.mean(1)>y.mean(1)).sum()))
            agg=q("joint_open")
            why["posterior_effect"]=test(base-q("prior_mix"),q("prior_mix"))
            why["feedback_effect"]=test(base-agg,agg)
            why["per_source"]=np.stack([v.mean(1) for v in (base,y,q("explicit"),q("direct"),floor)],1).round(8).tolist()
        else:why["per_source"]=np.stack([v.mean(1) for v in (base,q("open"),q("direct"),q("prior"),floor)],1).round(8).tolist()
        extra[split]=why
    return dict(label="secondary_only",panels=extra)


def eq(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:eq(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):eq(a,b)
    elif isinstance(x,float):assert abs(x-y)<=1.e-10
    else:assert x==y


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    obj=arg.parse_args()
    val=effects()
    if not obj.check:
        with OUTPUT.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(val,sort_keys=True,indent=2,allow_nan=False)+"\n")
    eq(val,load(OUTPUT))
    print("SECONDARY",LINE,"OK")
