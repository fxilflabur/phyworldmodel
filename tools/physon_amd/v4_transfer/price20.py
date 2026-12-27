"""Calibrate support usage on intact training geometries, never on cut or unseen specimens."""
from gate32 import R,read,persist,success
from parents20 import C,solid,timed
from learn20 import load
from families20 import family,design,geometry,probe_images
from grid19 import observe
from interior19 import estimate
from actions19 import action
from mechanics20 import run_volume
from reductions20 import volume
import numpy as np

from ledger20 import protect

# Cap, price, score exponent, retained unused credit, instantaneous cap multiple, clock offset
GRID=[(cap,price,8.,credit,lim,.0) for price in (.8,1.6,2.4,3.2,4.) for cap in (.035,.06,.10,.16)
      for credit,lim in ((0.,1.),(.94,4.))]
GRID+=[(.090,price,sharp,0.,1.,dt) for price in (1.8,2.8,4.) for sharp in (4.,16.) for dt in (-1.,1.)]


def evaluate(index):
    assert 0<=index<8
    seed=101+index//4
    j=index%4
    opt=read(R/"optics.json")
    code,_=design("V","vcal",j)
    m,rig,_=geometry(code)
    d=family(m,"V","vcal",j)
    p=d["prior"]
    net=solid(seed)
    model=load("B",seed)
    hazard=load("V",seed)
    images=probe_images(rig,d,"V","vcal",j)
    x=observe(m,rig,p,net,images,True)
    est=estimate(m,model,x,p,opt["prior"],opt["decode"])
    target=action(m,p,dict(material=d["field"],absent=d["gap"]),None,"strike")
    baseline=run_volume(m,p,est,net,"strike")
    ref,cols,_=volume(m,baseline,target)
    del baseline
    results=[]
    for i,params in enumerate(GRID):
        y,cost=timed(lambda:protect(m,p,est,net,"strike",hazard,params),64)
        values,names,trace=volume(m,y,target)
        assert names==cols
        results.append(dict(index=i,settings=params,values=values.tolist(),seconds=cost["seconds"],peak=cost["peak"]))
        if i%8==0:
            print("CAL",j,i,(values[:,:2].mean(0)/ref[:,:2].mean(0)).tolist(),flush=True)
        del y
    return dict(source="vcal",geometry=code,index=index,seed=seed,columns=cols,baseline=ref.tolist(),
                rows=results,work_units=64*(1+len(GRID)))


def objective(records,k):
    groups=[]
    names=records[0]["columns"]
    for j in range(4):
        items=[v for v in records if v["geometry"]==j]
        assert len(items)==2
        X=np.mean([a["rows"][k]["values"] for a in items],0)
        Y=np.mean([a["baseline"] for a in items],0)
        p,q=[dict(zip(names,t.mean(0))) for t in (X,Y)]
        ratio={name:p[name]/max(q[name],1.e-9) for name in ("leakage","support","pos","initial","earlier","later","j_err")}
        f1=lambda row:2*row["tp"]/max(2*row["tp"]+row["fp"]+row["fn"],1.)
        ratio.update(over=float((X[:,-2:]>1.05*Y[:,-2:]).mean()),f1=f1(p)-f1(q))
        groups.append(ratio)
    avg={s:float(np.mean([p[s] for p in groups])) for s in groups[0]}
    loss=0.
    for z in groups:
        for s,bar,unit in (("leakage",.943,.04),("support",1.04,.025),("pos",1.04,.035),("over",.20,.1)):
            loss+=max(0.,(z[s]-bar)/unit)**2
        loss+=max(0.,(-.008-z["f1"])/.01)**2
    total=loss+.90*avg["leakage"]+.28*avg["support"]+.15*avg["pos"]-.5*avg["f1"]+.15*avg["over"]
    return dict(settings=GRID[k],groups=groups,average=avg,cost=total,index=k)


def choose():
    success("reserve",8)
    records=[read(R/f"reserve/auditV_{j}.json")["result"] for j in range(8)]
    assert all(v["source"]=="vcal" for v in records)
    scores=[objective(records,i) for i in range(len(GRID))]
    chosen=min(scores,key=lambda s:s["cost"])
    persist("reserve",dict(source="vcal",scores=scores,choice=chosen["index"],policy=chosen["settings"]))
    print("VOLUME",chosen["index"],chosen["settings"],chosen["average"],flush=True)


def develop(task,index):
    if task=="audit":
        return evaluate(index)
    raise ValueError(task)


if __name__=="__main__":
    choose()
