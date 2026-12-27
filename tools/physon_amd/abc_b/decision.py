"""Pre-specified single primary comparison, pooled equal-duration origins."""
from analysis_shared import load,records,grid,crossed,events,stats,rel
import numpy as np

LABELS=["auto","record",*[f"{n:03b}" for n in range(8)],"causal"]


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    rows=list(records(path,"b-confirm"))
    assert len(rows)==256*8*2*11+64*8*2*2
    uniq={(r["split"],r["case"],r["seed"],r["origin"],r["arm"]) for r in rows}
    assert len(uniq)==len(rows)
    for k in ("work_gap","potential_gap"):
        assert max(float(r[k]) for r in rows)<2e-6
    output={}
    for label in ("all","19","32"):
        nominal=[r for r in rows if r["split"]=="test" and (label=="all" or r["origin"]==label)]
        rep=2 if label=="all" else 1
        groups={arm:[r for r in nominal if r["arm"]==arm] for arm in LABELS}
        scores={arm:stats(q,256,rep) for arm,q in groups.items()}
        assert scores["111"]["vel_worst"]==scores["111"]["pos_worst"]==0
        assert scores["000"]["vel"]==scores["auto"]["vel"]
        x={k:grid(q,"vel",256,rep) for k,q in groups.items()}
        diff=x["causal"]-x["auto"]
        compare=crossed(diff,1,cfg["rng"])
        a,b=scores["causal"],scores["auto"]
        compare.update({k:rel(a,b,k) for k in ("vel","ke","pos","mean_vel","mean_pos")})
        compare["f1"]=a["f1"]-b["f1"]
        effects={}
        for j,name in enumerate(("velocity","schedule","stiffness")):
            items=[x[key[:j]+"1"+key[j+1:]]-x[key] for key in LABELS[2:10] if key[j]=="0"]
            effects[name]=crossed(sum(items)/4.,3,cfg["rng"]+j+1)
        effects["schedule_x_stiffness"]=crossed(.5*sum(x[z+"11"]-x[z+"10"]-x[z+"01"]+x[z+"00"] for z in ("0","1")),1,cfg["rng"]+4)
        output[label]=dict(scores=scores,compare=compare,effects=effects)
    low={k:events([r for r in rows if r["arm"]==k and r["split"]=="low"]) for k in ("auto","causal")}
    p=output["all"]["compare"]
    checks=dict(effect=p["vel"]<=-.05,interval=p["corrected_hi"]<0,seeds=p["lower_seeds"]>=6,
                energy=p["ke"]<=0,position=p["pos"]<=.02,f1=p["f1"]>=-.01,low=low["causal"]["fp"]==0)
    return dict(chosen=cfg["chosen"],checks=checks,accepted=all(checks.values()),low=low,details=output)
