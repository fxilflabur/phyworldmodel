"""Locked analysis plan for the three concurrent tracks, usable without CUDA or PyTorch."""
import numpy as np
import csv
from pathlib import Path

STAGES=("FT8","FT9","FT10")
GROUPS={"main":(0,256),"low":(256,320),"stress":(320,448)}
PATHS={"FT8":tuple(name+"_"+k for name in ("X","XB") for k in ("HR","HOLD","REVISE","ENERGY")),
       "FT9":("OPEN","S","V","D","VD","A","VD8"),"FT10":("multi","homogeneous","ghost","uncut")}
PAIRS={
    "FT8":tuple((c+"_"+a,c+"_"+b) for c in ("X","XB") for a,b in
                (("ENERGY","HR"),("REVISE","HR"),("REVISE","HOLD"),("ENERGY","REVISE"))),
    "FT9":(("VD","OPEN"),("VD","V"),("V","S"),("VD","D"),("VD","A"),("VD8","VD"),
           ("S","OPEN"),("V","OPEN"),("D","OPEN"),("A","OPEN"),("VD","X_HR"),("VD8","X_ENERGY")),
    "FT10":(("multi","homogeneous"),("multi","ghost"),("multi","uncut"))}
PRIMARY={"FT8":(("X_ENERGY","X_HR"),("XB_ENERGY","XB_HR")),
         "FT9":PAIRS["FT9"][:2],"FT10":PAIRS["FT10"][:2]}
STATE={"FT8":2026128150,"FT9":2026129150,"FT10":2026130150}


def ratios(row,prefix):
    tp,fp,fn=(row[prefix+k] for k in ("tp","fp","fn"))
    def div(a,b):
        return a/b if b else None
    row.update({prefix+"f1":div(2*tp,2*tp+fp+fn),prefix+"precision":div(tp,tp+fp),prefix+"recall":div(tp,tp+fn)})


def individual(a,names,stage):
    d={k:float(v) for k,v in zip(names,a.mean(0))}
    ratios(d,"")
    ratios(d,"inter_" if stage=="FT10" else "all_")
    if stage=="FT10":
        d["max_overlap"]=float(a[:,names.index("overlap")].max())
        d["timing"]=d["fracture_timing"]/d["tp"] if d["tp"] else None
    if stage=="FT8":
        d["correct_fraction"]=d["retract_correct"]/d["retracted"] if d["retracted"] else None
        d["balance_max"]=float(abs(a[:,names.index("closure")]).max())
    return d


def avg(records):
    d={}
    for key in records[0]:
        present=[r[key] for r in records if r[key] is not None]
        d[key]=float(np.mean(present)) if present else None
    return d


def metrics(streams,names):
    rows=[]
    seeds=[]
    for stage,by_path in streams.items():
        for path,v in by_path.items():
            for g,(a,b) in GROUPS.items():
                label=dict(stage=stage,path=path,group="miss" if stage=="FT10" and g=="low" else g,n=b-a)
                part=v[a:b]
                values=[individual(part[:,j],names[stage],stage) for j in range(8)]
                total=avg(values)
                if "max_overlap" in total:
                    total["max_overlap"]=max(r["max_overlap"] for r in values)
                if "balance_max" in total:
                    total["balance_max"]=max(r["balance_max"] for r in values)
                rows.append(dict(**label,**total,p95=float(np.quantile(part[:,:,0].mean(1),.95))))
                seeds.extend(dict(**label,seed=101+j,**r) for j,r in enumerate(values))
    return rows,seeds


def contrast(streams,stage,names,group,draws=50000):
    a,b=GROUPS[group]
    n=b-a
    matrices=[]
    rows=[]
    for left,right in PAIRS[stage]:
        for metric in (("kin_abs","pos","vel","early_survivor","lost48","leak48") if stage=="FT8" else ("pos","vel","window")):
            def column(key):
                origin="FT8" if stage=="FT9" and key.startswith("X_") else stage
                return streams[origin][key][a:b,:,names[origin].index(metric)]
            x,y=column(left),column(right)
            delta=x-y
            matrices.append(delta)
            rows.append(dict(stage=stage,group=group,left=left,right=right,metric=metric,
                         primary=group=="main" and (left,right) in PRIMARY[stage] and metric==("kin_abs" if stage=="FT8" else "pos"),
                         estimate=float(x.mean()),base=float(y.mean()),delta=float(delta.mean()),
                         relative=float(delta.mean()/y.mean()) if y.mean() else None,wins=int((delta.mean(0)<0).sum()),
                         better=int((delta.mean(1)<0).sum())))
    mat=np.stack(matrices,-1).reshape(n,-1)
    rng=np.random.default_rng(STATE[stage]+int(group=="stress"))
    observations=[]
    for step in range(draws//500):
        idx=rng.integers(0,n,(500,n))
        seed=rng.integers(0,8,(500,8))
        count=np.bincount((idx+n*np.arange(500)[:,None]).ravel(),minlength=500*n).reshape(500,n)
        values=(count.astype(float)@mat).reshape(500,8,-1)/n
        observations.append(np.take_along_axis(values,seed[:,:,None],axis=1).mean(1))
    qs=np.quantile(np.concatenate(observations),[.025,.975,.0125,.9875],axis=0)
    for i,row in enumerate(rows):
        for j,k in enumerate(("lo","hi","lo975","hi975")):
            row[k]=float(qs[j,i])
    return rows


def decide(rows,comparisons):
    z={(r["stage"],r["path"],r["group"]):r for r in rows}
    gates=[]
    for r in comparisons:
        if not r["primary"]:
            continue
        stage,l,k=r["stage"],r["left"],r["right"]
        x=z[stage,l,"main"]
        y=z[stage,k,"main"]
        f1=x["f1"]-y["f1"]
        pos=x["pos"]/y["pos"]-1
        vel=x["vel"]/y["vel"]-1
        improvement=r["hi975"]<0 and r["wins"]>=6
        evidence=None
        support=None
        if stage=="FT8":
            false=z[stage,l,"low"]["all_fp"]
            evidence=x["early_survivor"]/y["early_survivor"]-1
            support=x["lost48"]/y["lost48"]-1
            gate=improvement and evidence<=-.2 and support<0 and pos<=.02 and vel<=.02 and f1>=-.01 and false==0
        elif stage=="FT9":
            false=z[stage,l,"low"]["all_fp"]
            gate=improvement and false==0 and (k!="OPEN" or (pos<=-.05 and vel<=.05 and f1>=-.01))
        else:
            false=z[stage,l,"miss"]["impulse"]
            gate=improvement and pos<=-.05 and false==0 and z[stage,l,"miss"]["hit"]==0
        gates.append(dict(stage=stage,left=l,right=k,metric=r["metric"],relative=r["relative"],low=r["lo975"],
                    high=r["hi975"],wins=r["wins"],better=r["better"],position=pos,velocity=vel,f1_gain=f1,
                    early=evidence,effective_support_loss=support,negative=false,significant=improvement,passed=bool(gate)))
    assert len(gates)==6
    return gates
