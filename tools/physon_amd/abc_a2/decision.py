"""Four primary comparisons and four separate mechanism comparisons."""
import numpy as np
from statistics import fmean
from analysis_shared import grid,stats,events,load,records,crossed,rel

NETS=("ft2","a1","single","masked","joint")
NAMES=NETS+("external","elastic")
PANELS={"test":256,"low":64,"place":64,"width":64}


def array(rows,key,n,method):
    if method in NETS:return grid(rows,key,n,2)
    a=np.full((n,2),np.nan)
    for q in rows:a[int(q["case"]),int(q["origin"]=="32")]=float(q[key])
    assert np.isfinite(a).all()
    return np.broadcast_to(a.mean(1,keepdims=True),(n,8))


def ratio(rows,num,denom):
    den=sum(float(v[denom]) for v in rows)
    return sum(float(v[num]) for v in rows)/den if den else None


def values(rows,n,method):
    y=array(rows,"gap",n,method).mean(1)
    ans={k:fmean(float(v[k]) for v in rows) for k in
         ("gap","lastgap","firstgap","permuted","order","order_ref","order_swap","ref","pred","arrived","early","pos","vel","ke")}
    ans.update(delay=ratio(rows,"delay","arrived"),region=ratio(rows,"break_hit","exists"),
               null_rate=ratio(rows,"null_fp_traces","null_n"),null_count=sum(int(float(r["null_n"])) for r in rows),
               p95=float(np.quantile(y,.95)),worst=float(y.max()),worst_id=int(y.argmax()))
    if method in NETS:ans.update(events(rows))
    ans["by_start"]={origin:fmean(float(r["gap"]) for r in rows if r["origin"]==origin) for origin in ("19","32")}
    ans["by_action"]={k:{field:fmean(float(v[k+"_"+field]) for v in rows) for field in ("pos","vel")} for k in ("LL","LR","RL","RR")}
    return ans


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    raw=list(records(path,"a-confirm"))
    assert len(raw)==448*4*(8*5+2)
    assert len({tuple(r[k] for k in ("case","origin","seed","bg","arm","split")) for r in raw})==len(raw)
    panels={}
    checks={};mechanisms={}
    for bg in ("clamp","field"):
        panels[bg]={}
        for split,n in PANELS.items():
            source=[r for r in raw if r["split"]==split and r["bg"]==bg]
            groups={s:[r for r in source if r["arm"]==s] for s in NAMES}
            x={s:array(q,"gap",n,s) for s,q in groups.items()}
            assert np.allclose(x["external"],array(groups["joint"],"ref",n,"joint"),rtol=.00001,atol=1e-7)
            table={s:values(q,n,s) for s,q in groups.items()}
            comparisons={}
            for arm in ("ft2","a1","single","masked","elastic"):
                v=crossed(x["joint"]-x[arm],4 if arm!="elastic" else 1,cfg["rng"])
                v.update(relative=rel(table["joint"],table[arm],"gap"),
                         order=rel(table["joint"],table[arm],"order"),
                         position=rel(table["joint"],table[arm],"pos"),
                         velocity=rel(table["joint"],table[arm],"vel"))
                comparisons[arm]=v
            panels[bg][split]=dict(table=table,effects=comparisons)
        low=panels[bg]["low"]["table"]
        nominal=panels[bg]["test"]
        a,b=nominal["table"]["joint"],nominal["table"]["ft2"]
        checks[bg]={}
        mechanisms[bg]={}
        for key in ("ft2","a1","single","masked"):
            diff=nominal["effects"][key]
            valid=diff["corrected_hi"]<0 and diff["lower_seeds"]>=6
            if key in ("ft2","a1"):
                checks[bg][key+"_interval_and_seeds"]=valid
                checks[bg][key+"_size"]=diff["relative"]<=-.05
            else:mechanisms[bg][key]=valid
        if bg=="field":low_ok=low["joint"]["fp"]==0
        else:
            low_ok=low["joint"]["fp"]<=low["ft2"]["fp"] and low["joint"]["null_rate"]<=low["ft2"]["null_rate"]
        checks[bg].update(position=rel(a,b,"pos")<=.02,velocity=rel(a,b,"vel")<=.02,
                          f1=a["f1"]-b["f1"]>=-.01,low=low_ok)
    return dict(accepted=all(all(v.values()) for v in checks.values()),checks=checks,mechanism=mechanisms,panels=panels)
