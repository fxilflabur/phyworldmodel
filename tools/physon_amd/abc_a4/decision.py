"""Separate the benefit of more feasible commands from the value of rolling feedback."""
from analysis_shared import load,details,records,grid,crossed
import numpy as np


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    rows=list(records(path,"a-confirm"))
    assert len(rows)==sum(cfg["panels"].values())*8*2*len(cfg["models"])
    assert len({(r["case"],r["seed"],r["origin"],r["split"],r["arm"]) for r in rows})==len(rows)
    panels={};ctrl=cfg["control"]
    for split,n in cfg["panels"].items():
        subset=[r for r in rows if r["split"]==split]
        panel={}
        for origin in ("all","19","32"):
            rep=2 if origin=="all" else 1
            groups={};tab={}
            for arm in cfg["models"]:
                g=[r for r in subset if r["arm"]==arm and (rep==2 or r["origin"]==origin)]
                groups[arm]=grid(g,"total",n,rep)
                assert all(float(r["impulse"])<=2.00001 and float(r["available"])+1e-6>=float(r["old_available"]) for r in g)
                tab[arm]={k:float(np.mean([float(r[k]) for r in g])) for k in g[0] if k not in ("case","seed","split","origin","arm","order")}
                tab[arm]["p95"]=float(np.quantile(groups[arm].mean(1),.95))
            floor=tab["roll"]["best"]
            def contrast(k,corr=1):
                test=groups["roll"];base=groups[k]
                ci=crossed(test-base,corr,seed=cfg["rng"])
                ci.update(relative=float(test.mean()/base.mean()-1.),control=k,
                          fraction=float((base.mean()-test.mean())/(base.mean()-floor)),
                          ceiling=float(1.-floor/base.mean()))
                return ci
            panel[origin]=dict(table=tab,original=contrast("a3",2),strong=contrast(ctrl,2),
                               rolling=contrast("open"),masked=contrast("silent"),replaced=contrast("swap"))
        panels[split]=panel
    test=panels["test"]["all"]
    def ok(q):return q["corrected_hi"]<0 and q["lower_seeds"]>=6
    a=test["original"];b=test["strong"]
    checks=dict(expansion=a["relative"]<=-.10 and ok(a),strong=b["fraction"]>=.05 and ok(b))
    mechanism=dict(rolling=ok(test["rolling"]),needs_read=ok(test["masked"]),correct_read=ok(test["replaced"]))
    demo=next(r["demo"] for r in details(path,"a-confirm") if r["demo"])
    return dict(accepted=all(checks.values()),checks=checks,mechanism=mechanism,panels=panels,demo=demo,control=ctrl)
