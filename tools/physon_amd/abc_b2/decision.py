"""Separate deployment and mechanism gates. Aggregate paired origins per material."""
from analysis_shared import load,details,records,grid,crossed,stats,events,rel
import numpy as np

METHODS=("ft2","b1","local","detach","joint")
SPLITS={"test":256,"place":128,"low":64}
LAGS=(1,2,4,8,16)


def avg(block,name,flag=None):
    terms=[float(r[name]) for r in block if not flag or float(r[flag])>0]
    return float(np.mean(terms)) if terms else None


def energy(q):
    keys=("internal","drive","drag","damping","dK","dU_geom","dU_k","removed_U","discrete")
    return {k:avg(q,k) for k in keys}


def regions(q):
    result={}
    for t in LAGS:
        groups={}
        for area in ("near","far"):
            base=area+str(t)+"_"
            valid=base+"valid"
            vals={x:avg(q,base+x,valid) for x in ("speed","v","imp","ke")}
            vals["cos"]=avg(q,base+"cos",base+"angles")
            vals["count"]=sum(float(r[valid])>0 and r["seed"]=="101" for r in q)
            vals["zero"]=int(sum(float(r[base+"zero"]) for r in q))
            if t==16:vals["phase"]=avg(q,area+"_phase",valid)
            groups[area]=vals
        result[str(t)]=groups
    return result


def score(rows,n,origin,cfg):
    samples=[r for r in rows if origin=="all" or r["origin"]==origin]
    rep=2 if origin=="all" else 1
    g={a:[r for r in samples if r["arm"]==a] for a in METHODS}
    table={a:stats(q,n,rep,("force","internal_impulse")) for a,q in g.items()}
    for arm,q in g.items():
        table[arm].update(energy=energy(q),near_force=avg(q,"near_force","has_event"),
                          near_imp=avg(q,"near_internal","has_event"),event_fraction=avg(q,"has_event"))
        if rep==1:table[arm]["regions"]=regions(q)
    x={a:grid(q,"vel",n,rep) for a,q in g.items()}
    ref=table["joint"]
    contrasts={}
    for arm in ("ft2","b1","local","detach"):
        b=table[arm]
        ci=crossed(x["joint"]-x[arm],2 if arm in ("local","detach") else 1,cfg["rng"])
        ci.update({k:rel(ref,b,k) for k in ("pos","vel","ke","mean_vel","force","internal_impulse")})
        ci["event"]=ref["f1"]-b["f1"]
        contrasts[arm]=ci
    return dict(table=table,contrasts=contrasts)


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    rows=list(records(path,"b-confirm"))
    assert len(rows)==sum(SPLITS.values())*2*8*5
    assert len({tuple(r[k] for k in ("split","seed","origin","arm","case")) for r in rows})==len(rows)
    checks={k:max(float(r[k]) for r in rows) for k in ("work_gap","potential_gap")}
    assert max(checks.values())<=2e-6
    panels={}
    for split,n in SPLITS.items():
        sub=[r for r in rows if r["split"]==split]
        if split=="low":
            panels[split]={arm:events([r for r in sub if r["arm"]==arm]) for arm in METHODS}
        else:panels[split]={o:score(sub,n,o,cfg) for o in ("all","19","32")}
    terms=panels["test"]["all"]["contrasts"]
    d=terms["ft2"]
    gates=dict(effect=d["vel"]<=-.05,interval=d["hi"]<0,seeds=d["lower_seeds"]>=6,position=d["pos"]<=.02,
               energy=d["ke"]<=0,event=d["event"]>=-.01,low=panels["low"]["joint"]["fp"]==0)
    mechanism={k:(terms[k]["corrected_hi"]<0 and terms[k]["lower_seeds"]>=6) for k in ("detach","local")}
    return dict(accepted=all(gates.values()),checks=gates,mechanism=mechanism,panels=panels,ledger=checks)
