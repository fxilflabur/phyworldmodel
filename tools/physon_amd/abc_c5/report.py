"""Descriptive decomposition only. The predeclared decisions stay in decision.py."""
import argparse,json
from pathlib import Path
import numpy as np
from analysis_shared import records,load,grid,crossed
LINE="c"
HERE=Path(__file__).resolve().parents[3]/"results"/"abc_c5"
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
        def q(tag,key):return grid(groups[tag],key,n,2)
        data=groups["posterior"]
        for k in ("brier","support","expected_position","confidence","nll"):
            base=q("constant",k)
            why[k]=test(q("posterior",k)-base,base)
        # Condition on separation of the two *predicted* histories, independently of true labels.
        bins={}
        for label,fn in (("same",lambda x:x==0.),("small",lambda x:0.<x<.005),("large",lambda x:x>=.005)):
            subset=[r for r in data if fn(float(r["difference"]))]
            if subset:
                bins[label]=dict(count=len(subset),**{k:float(np.mean([float(r[k]) for r in subset]))
                    for k in ("brier","nll","confidence","sharp","accuracy","broken")})
        why["contrast"]=bins
        why["ambiguous"]=float(np.mean([abs(float(r["p"])-.5)<.1 for r in data]))
        if split in ("paired","twins"):
            subsets={}
            for r in data:subsets.setdefault((r["case"],r["seed"]),{})[int(r["label"])]=float(r["p"])
            delta=np.array([d[1]-d[0] for d in subsets.values()])
            why["separation"]=dict(higher=float((delta>0).mean()),identical=float((delta==0).mean()),
                                   lower=float((delta<0).mean()),mean=float(delta.mean()))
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
