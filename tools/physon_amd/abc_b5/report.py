"""Descriptive decomposition only. The predeclared decisions stay in decision.py."""
import argparse,json
from pathlib import Path
import numpy as np
from analysis_shared import records,load,grid,crossed
LINE="b"
HERE=Path(__file__).resolve().parents[3]/"results"/"abc_b5"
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
        valid=np.array([float(r["commits"]) for r in groups["guard"]])
        why["decisions"]=dict(average=float(valid.mean()),max=int(valid.max()),nonzero=float((valid>0).mean()))
        for k in ("vel","ghost","lost","fn","fp","ke","internal_impulse","pos","end_ghost"):
            a=q("guard",k);base=q("b3",k)
            why[k]=test(a-base,base)
        g=q("guard","ghost")-q("b3","ghost")
        v=q("guard","vel")-q("b3","vel")
        lost=q("guard","lost")-q("b3","lost")
        missed=q("guard","fn")-q("b3","fn")
        why["tradeoff"]=dict(ghost_gain=int((g.mean(1)<0).sum()),speed_gain=int((v.mean(1)<0).sum()),
            ghost_better_speed_worse=int(((g.mean(1)<0)&(v.mean(1)>0)).sum()),
            missed_better_lost_worse=int(((missed.mean(1)<0)&(lost.mean(1)>0)).sum()))
        why["series"]=np.stack([q(m,k).mean(1) for k in ("vel","ghost","lost","fn","fp","commits")
                     for m in ("b3","guard")],1).round(8).tolist()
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
