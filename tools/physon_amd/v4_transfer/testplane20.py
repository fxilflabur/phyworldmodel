"""Non-test calibration of per-case support protection and matched controls."""
import numpy as np
import sys
from gate32 import R,read,persist,digest,success
from parents20 import C,prior_view,packets,baseline_model,ancestors,timed
from sheets20 import sheet
from learn20 import load
from metrics17 import force17
from fork17 import stop,resume
from policy20 import branch

# source, log-force slope, early and late expected loss cap, hazard guard, refresh, adaptation
GRID=[("student",s,b,b,0.,4,0.) for s in (1.,2.,3.,4.) for b in (.38,.50,.60,.70)]
GRID+=[("student",s,.55,b,u,4,0.) for s in (1.5,2.5) for b in (.45,.60,.72) for u in (.15,.32)]
GRID+=[(kind,2.,.55,b,0.,4,0.) for kind in ("prior","mix") for b in (.42,.53,.64,.72)]
GRID+=[("student",2.,.57,.57,0.,s,v) for s in (2,4) for v in (-.15,.15)]
METRICS=("drag255","lost255","leakage","support_cost","pos","kin_abs","tp","fp","fn","healthy_force")


def sheet_model(seed,seal=False):
    group=baseline_model("P",seed)
    group[-1]["calibrated"]=load("P",seed,seal)
    return group


def compact(m,y,d):
    values,names,_=force17(m,y,d)
    assert not y["violations"].any() and not (y["cause"]==3).any()
    return values[:,[names.index(k) for k in METRICS]]


def sums(a,b):
    x,y=a.mean(0),b.mean(0)
    r=x[:6]/y[:6]
    f1=lambda z:2*z[6]/(2*z[6]+z[7]+z[8]+1.e-10)
    changed=(a[:,0]<=.95*b[:,0])
    harmed=(a[:,1]>1.05*b[:,1])
    n=len(a)
    return dict(force=r[0],support=r[1],leakage=r[2],cost=r[3],pos=r[4],kin=r[5],f1=f1(x)-f1(y),
        both=float((changed&~harmed).sum())/n,over=float(harmed.sum())/n)


def evaluate(index):
    assert 0<=index<8
    mode=("X","XB")[index%2]
    j=(index//2)%2
    seed=101+index//4
    opt=ancestors()
    model=sheet_model(seed)
    m=model[0]
    d=sheet("cal",j*64)
    view=prior_view(d)
    seq=packets(m,d,mode=="XB")
    start=stop(model,view,seq)
    anchor=compact(m,resume(model,start,"LATCH",opt),d)
    old=compact(m,resume(model,start,"kv",opt),d)
    records=[]
    fixed=(start.x.clone(),start.first.clone())
    for k,params in enumerate(GRID):
        y,t=timed(lambda:branch(start,model[-1],params),64)
        val=compact(m,y,d)
        records.append(dict(index=k,setting=params,seconds=t["seconds"],peak=t["peak"],
                      score=sums(val,anchor),values=val.tolist()))
        del y
        if k%10==0:
            print("SWEEP",index,k,records[-1]["score"],flush=True)
    assert start.frame==48 and not start.record and not start.updates
    assert np.array_equal(fixed[0].cpu().numpy(),start.x.cpu().numpy()) and np.array_equal(fixed[1].cpu().numpy(),start.first.cpu().numpy())
    return dict(source="cal",seed=seed,mode=mode,block=j,index=index,columns=METRICS,rows=records,
                baseline=anchor.tolist(),old=old.tolist(),reference=sums(old,anchor),work_units=64*(len(GRID)+2))


def evaluate_candidate(data,k):
    groups={}
    penalties=[]
    levels=[]
    for j in (0,1):
        for mode in ("X","XB"):
            items=[a for a in data if a["block"]==j and a["mode"]==mode]
            assert len(items)==2
            a=np.mean([v["rows"][k]["values"] for v in items],axis=0)
            b=np.mean([v["baseline"] for v in items],axis=0)
            old=np.mean([v["old"] for v in items],axis=0)
            q=sums(a,b)
            prev=sums(old,b)
            q["gain"]=q["both"]-prev["both"]
            q["tail"]=q["over"]-prev["over"]
            groups[mode+str(j)]=q
            # Primary panel first. Include the noisy strata in the robustness penalty.
            exceed=[(q["force"]-.949)/.02,(q["support"]-1.04)/.05,(q["leakage"]-.999)/.05,
                    (q["cost"]-1.05)/.05,(q["pos"]-1.02)/.02,(q["kin"]-1.05)/.05,
                    (-q["f1"]-.01)/.02,(.105-q["gain"])/.12,(q["tail"]+.025)/.10]
            penalties.append(sum(max(0.,z)**2 for z in exceed)*(1. if j==0 else .30))
            levels.append(q["both"]-.30*q["over"]-1.1*q["support"]-.5*q["force"]-.5*q["leakage"])
    return dict(groups=groups,setting=GRID[k],score=float(np.mean(levels)-sum(penalties)),index=k)


def choose():
    success("gridp",8)
    d=[read(R/f"gridp/gridP_{j}.json")["result"] for j in range(8)]
    assert all(t["source"]=="cal" for t in d)
    rows=[evaluate_candidate(d,k) for k in range(len(GRID))]
    winner=max(rows,key=lambda q:q["score"])
    print("CHOSEN",winner,flush=True)
    persist("plane",dict(source="cal",scores=rows,choice=winner["index"],policy=winner["setting"]))


def develop(task,index):
    if task=="grid":
        return evaluate(index)
    raise ValueError(task)


if __name__=="__main__":
    choose()
