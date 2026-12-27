"""Probability and support gates. Two internal realizations form one family."""
import numpy as np
from analysis_shared import grid,crossed,details,records,load


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    rows=list(records(path,"c-confirm"))
    assert len(rows)==sum(cfg["panels"].values())*8*2*len(cfg["models"])
    assert len(rows)==len({(r["case"],r["variant"],r["seed"],r["split"],r["arm"]) for r in rows})
    results={};checks={}
    for split,n in cfg["panels"].items():
        groups={k:[r for r in rows if r["arm"]==k and r["split"]==split] for k in cfg["models"]}
        table={};bins=[]
        for arm,values in groups.items():
            q={k:float(grid(values,k,n,2).mean()) for k in values[0] if k not in ("case","variant","arm","split","seed")}
            q["ece"]=0.
            for j in range(10):
                selected=[r for r in values if min(int(float(r["p"])*10),9)==j]
                if not selected:continue
                m,l=[float(np.mean([float(r[k]) for r in selected])) for k in ("p","label")]
                q["ece"]+=len(selected)*abs(m-l)/len(values)
                if arm=="posterior":bins.append(dict(decile=j,forecast=m,actual=l,count=len(selected)))
            table[arm]=q
        tests={}
        for control in ("explicit","constant","permuted","hard"):
            for key in ("brier","nll","support"):
                x=grid(groups["posterior"],key,n,2)
                y=grid(groups[control],key,n,2)
                d=crossed(x-y,4 if control in ("explicit","constant") and key=="brier" else 1,seed=cfg["rng"]) if split in ("test","both") else dict(delta=float((x-y).mean()))
                d.update(relative=float(x.mean()/y.mean()-1.) if y.mean()>1.e-10 else None,control=control)
                tests[key+"_"+control]=d
        if split in ("test","both"):
            for control in ("explicit","constant"):
                x=tests["brier_"+control]
                checks[split+"_"+control]=x["corrected_hi"]<0 and x["lower_seeds"]>=6 and (control!="constant" or x["relative"]<=-.10)
            checks[split+"_support"]=tests["support_constant"]["delta"]<=0.
        if split=="blank":checks["fallback"]=all(abs(float(r["p"])-.5)<1.e-7 for r in groups["posterior"])
        if split=="twins":
            pairs={}
            for r in groups["posterior"]:
                pairs.setdefault((r["case"],r["seed"]),[]).append((float(r["p"]),r["label"]))
            checks["identical"]=all(a[0]==b[0] and a[1]!=b[1] for a,b in pairs.values())
        results[split]=dict(table=table,bins=bins,tests=tests)
    demo=next(r["demo"] for r in details(path,"c-confirm") if r["demo"])
    return dict(accepted=all(checks.values()),checks=checks,panels=results,demo=demo)
