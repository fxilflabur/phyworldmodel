"""Prespecified calibration grids, restricted to development sources."""
from statistics import mean
import numpy as np

LOCAL=((.60,.45),(.80,.60),(.80,.9),(.95,.75),(1.,.60),(1.,.8),(1.,1.),(.95,1.2),(1.1,.9))
FIXED=((.48,.22),(.62,.38),(.75,.55),(.9,.68),(1.,.88),(.92,.36))
POLICY15=[(k,p) for k,grid in (("local",LOCAL),("smooth",FIXED),("blocks",FIXED),("rigid",FIXED)) for p in grid]
TEMP=(.6,.8,1.,1.2,1.5,2.)
THRESHOLD=(.30,.40,.50,.60,.70)
GRID17=[(s,b,w,r) for s in (1.,2.) for b in (.65,1.,1.30) for w,r in ((.60,0.),(.95,0.),(.90,.55))]
LENGTHS={15:len(POLICY15),16:2,17:len(GRID17)+2}
DEVSEEDS=(101,102)


def choose15(rows):
    index={}
    loss=[]
    for i,r in enumerate(rows):
        values=r["rows"]
        c=mean(v["shape"]+.25*v["hidden"]+.07*v["vel"]+.006*v["j_err"]+
                   .015*(1.-v["f1"])+.12*v["pos"] for v in values)
        loss.append(c)
        key=POLICY15[i][0]
        if key not in index or c<loss[index[key]]:
            index[key]=i
    return {k:list(POLICY15[v][1]) for k,v in index.items()},loss


def choose16(rows):
    values=[q for z in rows for q in z["rows"]]
    brier=np.mean([z["brier"] for z in values],0)
    i=int(brier.argmin())
    f=np.mean([z["f1"][i] for z in values],0)
    j=int(f.argmax())
    return [TEMP[i],THRESHOLD[j]],dict(brier=brier.tolist(),at_temperature=f.tolist())


def choose17(rows):
    def aggregate(row):
        sets={}
        for k in ("X","XB"):
            values=[v for v in row["rows"] if v["mode"]==k]
            sets[k]={name:mean(v[name] for v in values) for name in values[0] if name not in ("mode","seed")}
        return sets
    baseline=aggregate(rows[-2])
    hr=aggregate(rows[-1])
    scores=[]
    for j,r in enumerate(rows[:-2]):
        values=aggregate(r)
        failed=0
        slack=[]
        loss=[]
        for k,x in values.items():
            base=baseline[k]
            u={n:x[n]/base[n] for n in x if base[n]}
            excess=[(u["drag255"]-.95)/.05,(u["leakage"]-1.)/.05,
                    (u["lost255"]-1.05)/.05,(u["support_cost"]-1.05)/.05,
                    (u["kin_abs"]-1.05)/.05,(u["pos"]-1.02)/.02,
                    (base["f1"]-.01-x["f1"])/.01,(x["drag255"]/hr[k]["drag255"]-1.)/.05]
            failed+=sum(v>0 for v in excess)
            slack.append(sum(max(v,0.)**2 for v in excess))
            loss.append(.29*u["drag255"]+.27*u["leakage"]+.12*u["support_cost"]+.08*u["lost255"]+
                        .12*u["pos"]+.07*u["kin_abs"]+.05*(1.-x["f1"]))
        scores.append((int(failed),mean(slack),mean(loss),j))
    return list(GRID17[min(scores)[-1]]),scores
