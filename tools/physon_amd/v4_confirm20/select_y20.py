"""Optical selection. True rest estimates or deadlines are visible only to the training objective."""
import sys
import numpy as np
import torch
from gate32 import W,R,read,persist,success,digest
from import20 import models,previous_lock
from generate_r20 import geometry,exposure,inversion,frames,probe_images,design,latent
from train_y20 import load
from monitor18 import predicted,decisions
from fork17 import unique
from matter16 import specimen
from refine19 import correct

THRESH=(.08,.15,.20,.25,.30,.40,.5,.60,.70,.80,.85,.90,.95,.98,.99,.995,.999)
WEIGHTS=(.30,.50,.70,.85,1.)
CRACK=(.25,.30,.35,.40,.45,.50,.55,.60)


def observe_head(m,rig,d,a,photos,seed,opt):
    z=load("A",seed)
    _,state=unique(a,d["prior"],photos,a["pre"])
    y=frames(rig,d,"cal",d["index"])
    base,tape=predicted(a["geom"],a["rig"],a["net"],d["prior"],state,y)
    results={}
    for name in ("still","kick"):
        h=tape[name]
        prior=a["gate"](h)
        open_at=decisions(h,prior,opt["alarm"],"learned")[0]
        logits,delta=z(h)
        target=[]
        for k in ("x","v"):
            diff=d[name][k][:,24,:m.bound]-base[k][:,24,:m.bound]
            target.append(specimen(diff-diff.mean(1,keepdim=True),m.axes(d["prior"])))
        expected=torch.cat(target,2)
        trials=[]
        for power in (.55,.8,1.,1.2,1.45):
            dx,dv=delta.split(3,2)
            guess=torch.cat((dx.clamp(-.12,.12),(dv*power).clamp(-.60,.60)),2)
            err=guess-guess.mean(1,keepdim=True)-expected
            x,v=err.split(3,2)
            trials.append(float((x.square().sum(2)+.09*v.square().sum(2)).mean()))
        results[name]=dict(old=open_at.any(1).cpu().tolist(),before=open_at[:,:-1].any(1).cpu().tolist(),
                           score=logits.sigmoid().cpu().tolist(),error=trials)
    return results


def observe_field(m,rig,d,a,photos,seed,opt):
    p=d["prior"]
    x,old=latent(a,m,rig,d,photos,opt)
    new=correct(m,p,a["net"],x,old,load("B",seed),(1.,.5))
    costs=[]
    for w in WEIGHTS:
        mu=torch.lerp(old["material"],new["material"],w)
        costs.append(float((mu-d["field"]).square().mean()))
    raw=float((old["material"]-d["field"]).square().mean())
    prob=new["prob"]
    truth=d["gap"]
    f1=[]
    for threshold in CRACK:
        pred=prob>=threshold
        f1.append(float(2.*(pred&truth).sum()/((pred.sum()+truth.sum()).clamp_min(1))))
    return dict(loss=costs,raw=raw,gate=float(new["gate"].mean()),f1=f1)


def collect(part,task,index):
    assert task=="tune" and part in "AB" and 0<=index<16
    code,kind=design(part,"cal",index)
    m,rig,_=geometry(code)
    d=(exposure if part=="A" else inversion)(m,"cal",index)
    d["index"]=index
    photos=probe_images(rig,d,part,"cal",index)
    opt=previous_lock()["policy"]
    rows=[]
    for seed in (101,102):
        a=models(part,seed)
        fn=observe_head if part=="A" else observe_field
        rows.append(dict(seed=seed,**fn(m,rig,d,a,photos,seed,opt)))
    return dict(source="cal",index=index,part=part,conditions=kind,geometry=code,rows=rows,work_units=128)


def choose():
    success("tuneab",32)
    bundles=[[read(R/f"tuneab/tune{k}_{i}.json")["result"] for i in range(16)] for k in "AB"]
    gate_trials=[]
    for t in THRESH:
        strata=[]
        for level in ("clean","noise","novel","both"):
            rows=[q for r in bundles[0] if r["conditions"]==level for q in r["rows"]]
            def rates(name):
                before=np.array([q[name]["before"] for q in rows])
                flag=np.array([q[name]["old"] for q in rows])
                proposal=np.array([q[name]["score"] for q in rows])
                return float(((~before if name=="kick" else True)&(flag|(proposal>=t))).mean())
            strata.append([rates("still"),rates("kick")])
        rates=np.array(strata)
        penalty=np.maximum(0.,rates[:,0]-np.array([.032,.075,.040,.075]))
        cost=.80*rates[:,0].mean()+25.*penalty.max()-rates[0,1]-.25*rates[:,1].mean()
        gate_trials.append(dict(threshold=t,rates=strata,cost=float(cost)))
    threshold=min(gate_trials,key=lambda x:x["cost"])["threshold"]
    dx=[r["kick"]["error"] for z in bundles[0] if z["conditions"]=="clean" for r in z["rows"]]
    errors=np.mean(dx,0)
    power=(.55,.8,1.,1.2,1.45)[int(errors.argmin())]
    clean,shift=[[r for z in bundles[1][lo:hi] for r in z["rows"]] for lo,hi in ((0,8),(8,16))]
    def relative(records):
        return np.mean([r["loss"] for r in records],0)/np.mean([r["raw"] for r in records])
    raw=relative(clean)
    hard=relative(shift)
    cost=.45*raw+hard+5.*np.maximum(0.,raw-1.05)
    alpha=WEIGHTS[int(cost.argmin())]
    ranks=.5*np.mean([t["f1"] for t in clean],0)+.5*np.mean([t["f1"] for t in shift],0)
    tau=CRACK[int(ranks.argmax())]
    persist("optical",dict(source="cal",terminal=[threshold,1.,power],field=[alpha,tau],gate_trials=gate_trials,
            end_errors=errors.tolist(),nominal=raw.tolist(),varied=hard.tolist(),links=ranks.tolist(),objective=cost.tolist()))
    print("CHOICE",threshold,power,alpha,tau,"gate",min(gate_trials,key=lambda x:x["cost"]),"change",raw,hard)


if __name__=="__main__":
    choose()
