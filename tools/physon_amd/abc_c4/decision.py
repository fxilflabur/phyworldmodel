"""Evaluate calibration and common-command prediction on unseen specimens."""
from analysis_shared import load,records,details,grid,crossed
import numpy as np


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    rows=list(records(path,"c-confirm"))
    assert len(rows)==sum(cfg["panels"].values())*8*len(cfg["methods"])
    assert len({(r["split"],r["seed"],r["arm"],r["case"]) for r in rows})==len(rows)
    cases={};checks={};examples={};audit={}
    for r in details(path,"c-confirm"):
        examples.update(r["demo"])
        for k,d in r["audit"].items():
            a=audit.setdefault(k,dict(count=0,delta=0.))
            a["count"]+=d["count"]
            a["delta"]=max(a["delta"],d["estimate"],d["physics"])
    for split,n in cfg["panels"].items():
        assert audit[split]["count"]==8*n and audit[split]["delta"]<1e-5
        selected=[r for r in rows if r["split"]==split]
        groups={};table={};tests={}
        for method in cfg["methods"]:
            g=groups[method]=[r for r in selected if r["arm"]==method]
            fields={}
            for col in g[0]:
                if col in ("case","seed","split","arm"):continue
                v=grid(g,col,n)
                fields[col]=float(v.mean()) if v.min()>=0. else None
                if fields[col] is None:assert method=="c3" and col.startswith(("uncorrected","shifted")) and (v==-1.).all()
            table[method]=fields
        for key in ("rps","reaction"):
            for method in sorted({cfg["controls"][key],"c3","kernel"}):
                x=grid(groups["posterior"],key,n)
                y=grid(groups[method],key,n)
                primary=method==cfg["controls"][key]
                d=crossed(x-y,4 if primary else 1,cfg["rng"])
                d.update(relative=float(x.mean()/y.mean()-1.),control=method)
                tests[key+"_"+method]=d
                if primary:
                    tests[key]=d
                    if split in ("test","both"):
                        checks[split+"_"+key]=d["corrected_hi"]<0 and d["lower_seeds"]>=6
        cases[split]=dict(table=table,**tests)
    twins=list(details(path,"c-checks"))
    assert len(twins)==8 and all(r["identical"] and r["pairs"]==64 for r in twins)
    twin={k:float(np.mean([r[k] for r in twins])) for k in ("bound","interval","covers_both")}
    return dict(accepted=all(checks.values()),checks=checks,controls=cfg["controls"],panels=cases,
                examples=examples,twins=twin,audit=audit)
