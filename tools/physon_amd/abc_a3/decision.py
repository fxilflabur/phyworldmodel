"""CPU-only audit of the predeclared 40x40 goal tasks."""
import numpy as np
from analysis_shared import load,details,records,grid,crossed


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    cand,ctrl=cfg["candidate"],cfg["control"]
    rows=list(records(path,"a-confirm"))
    assert len(rows)==sum(cfg["panels"].values())*8*2*len(cfg["methods"])
    assert len(set(tuple(r[k] for k in ("split","case","origin","arm","seed")) for r in rows))==len(rows)
    keys=("regret","total","track","collateral","achieved","hit","best","unreachable","avoidable","left","right","care","same","pulse_response")
    panels={}
    for split,n in cfg["panels"].items():
        subset=[r for r in rows if r["split"]==split]
        parts={}
        for origin in ("all","19","32"):
            rep=2 if origin=="all" else 1
            tab={};regs={}
            for method in cfg["methods"]:
                g=[r for r in subset if r["arm"]==method and (rep==2 or r["origin"]==origin)]
                assert len(g)==n*rep*8
                regs[method]=grid(g,"regret",n,rep)
                m={k:float(np.mean([float(r[k]) for r in g])) for k in keys}
                m.update(p95=float(np.quantile(regs[method].mean(1),.95)))
                if method!="random":
                    assert all(len(r["order"])==24 and set(r["order"])<=set("0123") for r in g)
                    m["mix"]=[sum(r["order"].count(str(i)) for r in g)/(24*len(g)) for i in range(4)]
                tab[method]=m
            tests={}
            for name,a,b in (("main",cand,ctrl),("increment","rank","a2"),("readout","rank","blind"),("direct","a2","elastic")):
                ci=crossed(regs[a]-regs[b],seed=cfg["rng"])
                ci.update(change=float(regs[a].mean()/regs[b].mean()-1.),candidate=a,control=b)
                tests[name]=ci
            parts[origin]=dict(table=tab,**tests)
        panels[split]=parts
    m=panels["test"]["all"]["main"]
    checks=dict(effect=m["change"]<=-.10,confidence=m["hi"]<0,seeds=m["lower_seeds"]>=6)
    sample=next(row["sample"] for row in details(path,"a-confirm") if "sample" in row)
    return dict(accepted=all(checks.values()),checks=checks,selected=cand,control=ctrl,panels=panels,sample=sample)
