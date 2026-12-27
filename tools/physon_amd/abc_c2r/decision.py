"""Locked transfer comparisons. Confidences condition on the listed synthetic law families."""
from analysis_shared import grid,records,details,load,digest,events,crossed,rel,stats
import numpy as np
from statistics import fmean

SIZES={"test":256,"place":256,"width":128,"both":128,"low":64}
LEARNED=("norm","raw","blind","swap")
FIXED=("variation",)


def vector(cells,key,n,method):
    if method in LEARNED:return grid(cells,key,n)
    assert len(cells)==n and {int(r["case"]) for r in cells}==set(range(n))
    fixed=np.array([float(r[key]) for r in sorted(cells,key=lambda r:int(r["case"]))])
    return np.broadcast_to(fixed[:,None],(n,8))


def rate(cells,num,den):
    d=sum(float(r[den]) for r in cells)
    if d==0:return None
    return sum(float(r[num]) for r in cells)/d


def totals(cells):
    out={k:fmean(float(r[k]) for r in cells) for k in ("life","brier","pos","vel","mean_pos","mean_vel","ke","ke_path",
            "force","slope","bias","event_fp","event_fn","censored","hold_shift","hold_true")}
    for f in ("local","once","order"):
        out[f+"_rank"]=rate(cells,f+"_score",f+"_n")
        out[f+"_valid"]=fmean(float(v[f+"_n"]) for v in cells)
        out[f+"_false"]=fmean(float(v[f+"_false"]) for v in cells)
    if cells[0]["arm"] in FIXED:
        tp,fp,fn=(sum(float(r[k]) for r in cells) for k in ("tp","fp","fn"))
        out.update(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None)
    else:out.update(events(cells))
    return out


def evaluate(path):
    cfg=load(path/"lock.json")["settings"]
    sel=cfg["chosen"]
    calibration=list(records(path,"c-cal"))
    cal={m:totals([r for r in calibration if r["arm"]==m]) for m in ("raw","variation")}
    assert sel=="raw"
    data=list(records(path,"c-confirm"))
    assert len(data)==sum(SIZES.values())*(4*8+1)
    assert len({(r["arm"],r["split"],r["case"],r["seed"]) for r in data})==len(data)
    results={}
    for split,n in SIZES.items():
        groups={a:[r for r in data if r["arm"]==a and r["split"]==split] for a in (*LEARNED,*FIXED)}
        vals={a:vector(x,"life",n,a) for a,x in groups.items()}
        table={a:totals(cells) for a,cells in groups.items()}
        for a,y in vals.items():
            mean=y.mean(1)
            table[a].update(p95=float(np.quantile(mean,.95)),worst=float(mean.max()),worst_id=int(mean.argmax()))
        t=table["norm"]
        b=table[sel]
        d=crossed(vals["norm"]-vals[sel],2,cfg["rng"])
        d.update(relative=rel(t,b,"life") if b["life"] else None,
                 position=rel(t,b,"pos"),velocity=rel(t,b,"vel"),
                 f1=t["f1"]-b["f1"] if t["f1"] is not None and b["f1"] is not None else None)
        comp={name:crossed(vals["norm"]-vals[name],2,cfg["rng"]+1) for name in ("blind","swap","variation")}
        ids=4 if split=="low" else 2
        family={i:{m:totals([r for r in rows if int(r["case"])%ids==i]) for m,rows in groups.items()} for i in range(ids)}
        numeric={}
        for label,flag in (("512","ref_check"),("1024","deep_check")):
            v=[r for r in groups["norm"] if int(r[flag])]
            if not v:continue
            assert len(v)==n
            numeric[label]=dict(n=n,flips=int(sum(float(r["flips"+label]) for r in v)),orders=int(sum(float(r["change"+label]) for r in v)),
                                time=fmean(float(r["resolution"+label]) for r in v))
        secondary={}
        for step in ([512,1024] if split in ("test","place") else [512]):
            k="restricted"+str(step)
            x=vector(groups["norm"],k,n,"norm")
            comparisons={}
            for arm in ("raw","variation"):
                y=vector(groups[arm],k,n,arm)
                comparisons[arm]=dict(**crossed(x-y,2,cfg["rng"]),candidate=float(x.mean()),reference=float(y.mean()))
            secondary[str(step)]=comparisons
        results[split]=dict(table=table,main=d,controls=comp,family=family,refinement=numeric,paired_resolution=secondary)
    checks={}
    for s in ("test","place"):
        t=results[s]["main"]
        checks[s]=dict(effect=t["relative"]<=-.05,interval=t["corrected_hi"]<0,seeds=t["lower_seeds"]>=6,
                       position=t["position"]<=.02,velocity=t["velocity"]<=.02,event=t["f1"]>=-.01,
                       low=results["low"]["table"]["norm"]["fp"]==0)
    analytic={}
    for s in ("test","place"):
        comp=results[s]["controls"]["variation"]
        left=results[s]["table"]["norm"]
        base=results[s]["table"]["variation"]
        analytic[s]=dict(relative=rel(left,base,"life"),effect=rel(left,base,"life")<=-.10,
            interval=comp["corrected_hi"]<0,seeds=comp["lower_seeds"]>=6,position=rel(left,base,"pos")<=.02,
            velocity=rel(left,base,"vel")<=.02,event=left["f1"]-base["f1"]>=-.01,low=results["low"]["table"]["norm"]["fp"]==0)
    return dict(accepted=all(all(v.values()) for v in checks.values()),selected=sel,checks=checks,analytic=analytic,panels=results)
