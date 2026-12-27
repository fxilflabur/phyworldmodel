"""Post-primary independent invariance and identification audit."""
import os
from pathlib import Path
import json, hashlib
import numpy as np
import torch
import plate as P
from learn import strict
from trial import SEEDS,RECORD,S,read,dump,digest,source,now,save_rows
from scoring import estimates,concordance
from memory import ARMS

ORIGINAL=Path(os.environ["W"]).parent/"v07"
PARENT="566e7820e7924e2f46c1293afc4ef17ef344073ccdab2565e9a15a34f0626980"


def inputs():
    path=ORIGINAL/"records/lock.json"
    assert digest(path)==PARENT
    lock=read(path)
    for k,h in lock["weights"].items():assert digest(S/"models"/k)==h
    for k,h in lock["program"].items():assert digest(ORIGINAL/k)==h
    return lock


def freeze():
    inputs()
    from trial import utc
    print("SUPPLEMENT LOCK",dump(RECORD/"additional.json",
          dict(parent=PARENT,program=source(),seeds=SEEDS,first=43900000,n=256,utc=utc())))


def experiment(m,start,n):
    s=P.source(m,"sweep",start,n)
    cmd=s["program"]
    # spatial coefficient is an unreported local fixture response.
    for i in range(n):
        w=cmd[i,4,:30,1].view(6,5)
        h=cmd[i,5,:30,1].view(6,5)
        ix=torch.nonzero(w.abs().sum(1)>0).flatten()
        assert len(ix)==5
        k=ix[(start+i)%5]
        w[k]=-w[k];h[k]=-h[k]
        cmd[i,3]=cmd[i,4]
        cmd[i,3,:30,1]=w.roll(2,0).flatten()
    # histories are west, east and an order-only permutation of west.
    j=torch.arange(n*6,device=m.device)
    hist=torch.as_tensor([4,5,3],device=m.device)[j%3]
    x,z=P.preload(m,s,2+(j//3)%2,hist,j//6)
    def by(v):return v.reshape(n,2,3,*v.shape[1:])
    for key in ("control","live","soft","fatigue","probe"):
        a=by(x[key])
        assert (a==a[:,:,:1]).all(),key
    r=by(x["r"])
    peaks=r.amax(3)
    assert (peaks==peaks[:,:,:1]).all()
    assert (r[:,:,:,-2:]==0.).all()
    assert (r[:,:,:1]!=r[:,:,1:2]).any()
    q=by(z["q"])
    err=float((q[:,:,0]-q[:,:,2]).abs().max())
    assert err<2.e-7
    return x,z,err


@torch.no_grad()
def execute(arm,idx,graph):
    assert arm=="audit" and 0<=idx<4
    lock=inputs()
    assert read(RECORD/"additional.json")["program"]==source()
    strict()
    m=P.Plate()
    launch=now()
    # Distinct warm-up examples. They are not included in the comparison.
    if idx==0:
        w,t,_=experiment(m,300,12)
        P.probe(m,w,t,256)
    tic=now()
    x,z,err=experiment(m,idx*64,64)
    refs=[]
    peak=0.
    timing=[]
    for steps in (256,512,1024):
        at=now()
        out=P.probe(m,x,z,steps)
        refs.append(out["hit"].reshape(-1,2,3))
        peak=max(peak,float(out["residual"].max()))
        timing.append(dict(n=384,steps=steps,s=now()-at))
    true=refs[0]
    sign=lambda a:(a[:,:,1]-a[:,:,0]).sign()
    valid=sign(true)!=0
    stats=dict(eligible=int(valid.sum()),tied=int((~valid).sum()),
               changed512=int((sign(true)!=sign(refs[1])).sum()),changed1024=int((sign(true)!=sign(refs[2])).sum()),
               change_fine=int((sign(refs[2])!=sign(refs[1])).sum()),negative=int((true[:,:,0]!=true[:,:,2]).sum()),
               q_rounding=err)
    rows=[]
    for seed in SEEDS:
        for name in (*ARMS,"rule","variation") if seed==101 else ARMS:
            pred=estimates(m,x,seed,name,lock["weights"])
            y=P.probe(m,x,pred,256)
            peak=max(peak,float(y["residual"].max()))
            hit=y["hit"].reshape(-1,2,3)
            if name in ("peak","current","command"):assert (hit==hit[:,:,:1]).all()
            ok,credit=concordance(true,hit,0,1)
            eq=hit[:,:,0]==hit[:,:,2]
            a=torch.stack([ok,credit,(~eq).float(),(hit[:,:,0]-hit[:,:,2]).abs().float()],2).cpu().tolist()
            for j,items in enumerate(a):
                for g,pair in enumerate(items):
                    rows.append(dict(arm=name,seed=seed,case=idx*64+j,law=2+g,valid=int(pair[0]),correct=pair[1],
                                     negative_change=int(pair[2]),negative_steps=int(pair[3])))
        print(idx,seed,stats,round(now()-tic,3),flush=True)
    return dict(**save_rows(f"pairs_{idx}",rows),summary=stats,physics=peak,violations=0,reference_units=3*384,
                work_units=(8*5+2)*384,timing=timing,wall_s=now()-launch,study_s=now()-tic)


if __name__=="__main__":freeze()
