"""Calibration of a common risk rule on non-test sheet responses. NumPy only."""
import json
import sys
from statistics import mean
from pathlib import Path
import numpy as np

# No access to any future material label or shot identifier at dispatch.
GRID=[(s,.36,b,t,.15,4) for s in (1.45,2.5,3.5) for b in (.62,.68,.74) for t in (.025,.070)]
GRID+=[(2.25,.48,b,t,h,2) for b in (.61,.67) for t in (.035,.075) for h in (.055,.235)]
GRID+=[(2.5,.54,b,.18,.15,4) for b in (.605,.625,.645)]
GRID+=[(1.8,.48,.63,.05,0.,4)]
COLUMNS=("drag255","lost255","leakage","support_cost","pos","kin_abs","tp","fp","fn","healthy_force")


def trial(task,index):
    if task=="grid":
        assert 0<=index<16
        return index%8,101+index//8,GRID
    from gate32 import R,read
    assert task=="compare" and 0<=index<24
    return index%8,103+index//8,[GRID[k] for k in read(R/"choice.json")["indices"]]


def grade(q,b):
    u,v=q.mean(0),b.mean(0)
    ratio=u[:6]/v[:6]
    f1=lambda t:2*t[6]/(2*t[6]+t[7]+t[8])
    force=q[:,0]<=.95*b[:,0]
    safe=q[:,1]<=1.05*b[:,1]
    return dict(force=float(ratio[0]),support=float(ratio[1]),impulse=float(ratio[2]),
           lost_window=float(ratio[3]),pos=float(ratio[4]),kinetic=float(ratio[5]),f1=float(f1(u)-f1(v)),
           both=float(np.mean(force&safe)),over=float(np.mean(~safe)))


def summarize(data,indices):
    report=[]
    for i,k in enumerate(indices):
        rows={}
        for name in ("X","XB"):
            for group in ("ordinary","noisy"):
                seq=[x for x in data if (x["block"]%2==1)==(group=="noisy")]
                cases,original,first,base=[],[],[],[]
                for j in sorted(set(x["block"] for x in seq)):
                    group_rows=[v for d in seq if d["block"]==j for v in d["conditions"] if v["mode"]==name]
                    cases.append(np.mean([q["rows"][i]["values"] for q in group_rows],axis=0))
                    assert all(list(q["rows"][i]["params"])==list(GRID[k]) for q in group_rows)
                    for z,label in ((original,"old"),(first,"first"),(base,"baseline")):
                        z.append(np.mean([q[label] for q in group_rows],axis=0))
                ref=np.concatenate(base)
                q=grade(np.concatenate(cases),ref)
                parent=grade(np.concatenate(original),ref)
                initial=grade(np.concatenate(first),ref)
                q["gain"]=q["both"]-parent["both"]
                q["tail"]=q["over"]-parent["over"]
                q["over_first"]=q["both"]-initial["both"]
                rows[name+"_"+group]=q
        risks=[]
        utilities=[]
        for s,q in rows.items():
            # Greater weight on the registered nominal population, include noisy diagnostics.
            w=1. if s.endswith("ordinary") else .18
            constraints=((q["force"]-.945)/.02,(q["support"]-1.04)/.05,(q["impulse"]-.995)/.02,
                (q["lost_window"]-1.04)/.05,(q["pos"]-1.02)/.02,(q["kinetic"]-1.05)/.025,
                (-q["f1"]-.01)/.01,(.14-q["gain"])/.12,(q["tail"]+.03)/.1)
            risks.append(w*sum(max(0.,v)**2 for v in constraints))
            utilities.append(w*(2.*q["both"]-.25*q["over"]+.50*q["over_first"]-q["force"]-.35*q["support"]))
        report.append(dict(index=k,settings=GRID[k],cells=rows,score=sum(utilities)-sum(risks)))
    return sorted(report,key=lambda x:-x["score"])


def select(mode):
    from gate32 import R,read,persist,success,digest
    if mode=="grid":
        success("margin",16)
        data=[read(R/f"margin/gridP_{j}.json")["result"] for j in range(16)]
        assert set(v["seed"] for v in data)=={101,102}
        report=summarize(data,list(range(len(GRID))))
        keep=[v["index"] for v in report[:5]]
        persist("choice",dict(source="cal",indices=keep,ranking=report))
        print("CAL-1",keep,report[0],flush=True)
    else:
        success("finalp",24)
        indices=read(R/"choice.json")["indices"]
        data=[read(R/f"finalp/compareP_{j}.json")["result"] for j in range(24)]
        assert set(v["seed"] for v in data)=={103,104,105}
        report=summarize(data,indices)
        persist("costs",dict(source="cal",choices=digest(R/"choice.json"),ranking=report,params=report[0]["settings"]))
        print("CAL-2",report[0],flush=True)


if __name__=="__main__":
    select(sys.argv[1])
