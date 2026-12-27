"""Complement the predeclared primary comparison with pooled event-aligned diagnostics."""
import csv,json
from pathlib import Path
from collections import defaultdict
from statistics import fmean
import numpy as np
from analysis_shared import records,load,grid,crossed

def analyze(folder):
    data=list(records(folder,"b-confirm"))
    groups=defaultdict(list)
    for r in data:
        if r["split"]=="test":groups[r["origin"],r["arm"]].append(r)
    work=[];lag=[];moments=[]
    for (o,arm),rows in sorted(groups.items()):
        assert len(rows)==2048
        first=[v for v in rows if v["seed"]=="101"]
        core=dict(origin=int(o),arm=arm)
        out={k:fmean(float(q[k]) for q in rows) for k in ("internal","drive","drag","damping","dK","dU_geom","dU_k","removed_U","discrete")}
        for k in ("work_gap","potential_gap"):out["max_"+k]=max(float(q[k]) for q in rows)
        work.append(dict(**core,**out))
        for tick in (1,2,4,8,16):
            for reg in ("near","far"):
                name=f"{reg}{tick}_"
                pick=[q for q in rows if float(q[name+"valid"])>0]
                use=[q for q in pick if float(q[name+"angles"])>0]
                base=dict(**core,lag=tick,area=reg,n=sum(float(q[name+"valid"])>0 for q in first),
                          no_event=sum(float(q["has_event"])==0 for q in first),
                          too_late=sum(float(q["has_event"]) and not float(q[f"valid_{tick}"]) for q in first),
                          zero_vectors=int(sum(float(q[name+"zero"]) for q in pick)),
                          angle_denominator=int(sum(float(q[name+"angles"]) for q in use)))
                values={k:fmean(float(q[name+k]) for q in pick) for k in ("v","speed","imp","ke")}
                values["cos"]=fmean(float(q[name+"cos"]) for q in use)
                values["phase"]=fmean(float(q[reg+"_phase"]) for q in pick) if tick==16 else ""
                lag.append(dict(**base,**values))
        if arm=="auto":
            # Read the raw per-source columns to avoid reusing official summaries.
            for ctrl in ("record","100","010","001","011","causal"):
                a=grid(rows,"vel",256)
                b=grid(groups[o,ctrl],"vel",256)
                changes=crossed(b-a,1,42190200+int(o))
                moments.append(dict(**core,against=ctrl,relative=float(b.mean()/a.mean()-1),**changes))
    return dict(energy=work,regional=lag,intervention=moments)


def write(folder):
    q=analyze(folder/"records")
    out=folder.parent/"abc_b_audit"
    out.mkdir(exist_ok=True)
    for name,rows in q.items():
        with (out/(name+".csv")).open("x",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

if __name__=="__main__":
    import sys
    write(Path(sys.argv[1]))
