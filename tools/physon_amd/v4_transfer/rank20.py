"""Pre-blind choice from five finite development grids. Pure NumPy for replay."""
import numpy as np

FAMILIES={"initial":"volume","focus":"focus","reserve":"reserve","timely":"timely","residual":"residual"}
FOLDS=(16,17,18,19,32,33,34,35)


def candidates(grids):
    selected=[]
    for kind,source in FAMILIES.items():
        row=grids[source]
        picks=[row["choice"]]
        for max_tail in (.23,.30):
            options=[]
            for t in row["scores"]:
                v=t["average"]
                if v["over"]<=max_tail and v["support"]<=1.05 and v["pos"]<=1.05 and v["f1"]>=-.01:
                    options.append((v["leakage"],t["index"]))
            if options:
                picks.append(min(options)[1])
        for i in dict.fromkeys(picks):
            selected.append([kind,i,row["scores"][i]["settings"]])
    return selected


def assignment(index):
    assert 0<=index<32
    return FOLDS[index//4],103+index%4


def scoring(z,cols):
    m=dict(zip(cols,z.mean(0)))
    m["f1"]=2*m["tp"]/max(2*m["tp"]+m["fp"]+m["fn"],1.)
    return m


def assess(x,y,cols):
    a,b=scoring(x,cols),scoring(y,cols)
    scores={k:float(a[k]/b[k]) for k in ("leakage","support","pos")}
    scores["over"]=float((x[:,-2:]>1.05*y[:,-2:]).mean())
    scores["f1"]=float(a["f1"]-b["f1"])
    return scores


def penalty(q):
    excess=[(q["leakage"]-.94)/.020,(q["support"]-1.04)/.02,(q["pos"]-1.04)/.02,
            (q["over"]-.22)/.09,(-.008-q["f1"])/.005]
    return sum(max(0.,v)**2 for v in excess)


def rank(records,cells):
    assert len(records)==32
    names=records[0]["columns"]
    def average(index):
        def sample(row):
            return row["baseline"] if index is None else row["choices"][index]["values"]
        combined=np.stack([np.mean([sample(d) for d in records if d["j"]==j],0) for j in FOLDS])
        return combined.reshape(2,4,32,-1).transpose(1,0,2,3).reshape(4,64,-1)
    y=average(None)
    rows=[]
    for index,params in enumerate(cells):
        x=average(index)
        groups=[assess(a,b,names) for a,b in zip(x,y)]
        pool=assess(x.reshape(256,-1),y.reshape(256,-1),names)
        cost=penalty(pool)+penalty(groups[0])+.12*max(map(penalty,groups))
        cost+=.95*pool["leakage"]+.20*pool["support"]+.15*pool["over"]+.04*pool["pos"]
        rows.append(dict(index=index,policy=params,groups=groups,average=pool,cost=float(cost)))
    chosen=min(rows,key=lambda z:z["cost"])
    return rows,chosen
