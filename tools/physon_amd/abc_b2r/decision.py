"""Factorial treatment effects. F1 is a ratio of pooled per-seed counts."""
import numpy as np
from analysis_shared import load,records,events,crossed,grid,rel,stats

ARMS=("v00","v10","v01","v11")


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    all_rows=list(records(path,"b-confirm"))
    assert len(all_rows)==320*8*4*2
    assert len({tuple(r[k] for k in ("seed","arm","case","split","origin")) for r in all_rows})==len(all_rows)
    low={k:events([r for r in all_rows if r["arm"]==k and r["split"]=="low"]) for k in ARMS}
    output={}
    for at in ("all","19","32"):
        g={k:[r for r in all_rows if r["arm"]==k and r["split"]=="test" and (at=="all" or r["origin"]==at)] for k in ARMS}
        reps=2 if at=="all" else 1
        table={k:stats(v,256,reps) for k,v in g.items()}
        contrasts={}
        for metric in ("vel","ke","f1"):
            if metric=="f1":
                # Descriptive factorial comparison of the published micro F1 estimates.
                x,y,z,w=(table[k]["f1"] for k in ARMS)
                contrasts[metric]=dict(k=(y-x+w-z)/2,e=(z-x+w-y)/2,interaction=w-z-y+x)
            else:
                x,y,z,w=(grid(g[k],metric,256,reps) for k in ARMS)
                effects=dict(k=(y-x+w-z)/2,e=(z-x+w-y)/2,interaction=w-z-y+x)
                contrasts[metric]={name:crossed(a,3,cfg["rng"]+1) for name,a in effects.items()}
                contrasts[metric]["primary"]=crossed(y-x,1,cfg["rng"])
                contrasts[metric]["repeat"]=crossed(w-x,1,cfg["rng"])
        a,b=table["v10"],table["v00"]
        v=contrasts["vel"]["primary"]
        checks=dict(size=rel(a,b,"vel")<=-.05,interval=v["hi"]<0,seeds=v["lower_seeds"]>=6,
                    position=rel(a,b,"pos")<=.02,energy=rel(a,b,"ke")<=0,event=a["f1"]-b["f1"]>=-.01,
                    low=low["v10"]["fp"]==0)
        output[at]=dict(table=table,contrasts=contrasts,checks=checks)
    return dict(accepted=all(output["all"]["checks"].values()),low=low,panels=output)
