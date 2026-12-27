"""Calibrate an honest motion-only baseline and a common material fusion on separate cases."""
from dataclasses import asdict
from statistics import mean
import sys
import torch
from gate32 import R,W,S,read,persist,digest,success
from inputs7 import data,load_core,PRIORS,SEEDS
from pilot7 import elapsed,accelerated,packets
from observer7 import prior_view
from engine7 import predict,Policy
from physics4 import prepare_mesh
from world4 import strict
import core32 as C

GAINS=((.75,.5),(.90,1.),(1.,1.5),(.95,.0),(1.,2.),(.95,.5),(.95,1.5),(.8,1.5))
# Stiffness posterior, hazard interpolation, probable loss of effective stiffness, hard missed-link cutoff.
MIX=((.35,.10,.40,.75),(.65,.20,.70,.75),(.85,.35,.95,.75),(.95,.10,1.,.55),
     (.65,.45,1.,.55),(.90,.70,1.,.85),(.85,.05,1.,.85),(.75,.15,.85,.65))
CAL_SEEDS=(101,102)


def score(y,d):
    target=d["first"]
    actual=(target>192)&(target<=256)
    later=(y["first"]>192)&(y["first"]<=256)&(target>192)
    f1=float(2*(later&actual).sum()/(actual.sum()+later.sum()).clamp_min(1))
    end=float((y["x"][:,-1]-d["x"][:,64]).norm(dim=-1).mean())
    vel=float((y["v"][:,-1]-d["v"][:,64]).norm(dim=-1).mean())
    window=float((y["x"][:,17:]-d["x"][:,49:]).norm(dim=-1).mean())
    whole=float((y["x"][:,1:]-d["x"][:,33:]).norm(dim=-1).mean())
    return dict(end=end,vel=vel,window=window,full=whole,f1=f1,
                objective=.45*end/.018+.25*vel/.014+.15*window/.012+.15*(1.-f1))


def reset(p,i):
    x=read(R/"gain.json")["values"][p]["index"]
    return Policy(*GAINS[x],*MIX[i])


def choice(p):
    return reset(p,read(R/"fusion.json")["values"][p]["index"])


def basic(p):
    return Policy(*GAINS[read(R/"gain.json")["values"][p]["index"]])


@torch.no_grad()
def run(p,i,material):
    assert p in PRIORS and not (R/"lock.json").exists()
    strict()
    success("speed-r1",1)
    m=prepare_mesh(C.Mesh())
    d=data("cal")
    view=prior_view(d)
    packs=[packets(m,d,z) for z in (False,True)]
    paths=("I","M") if material else ("K",)
    rule=reset(p,i) if material else Policy(*GAINS[i])
    rows=[]
    for seed in CAL_SEEDS:
        base=load_core(p,seed,accelerated())
        obs=None
        if material:
            from learn7 import reload_observer
            obs=reload_observer(p,seed)
        warm=predict(m,base,obs,view,packs[1][:1],paths[0],rule,stop=37)
        del warm
        for arm in paths:
            for name,pack in zip(("X","XB"),packs):
                y,t=elapsed(lambda:predict(m,base,obs,view,pack,arm,rule))
                rows.append(dict(seed=seed,path=arm,mode=name,perf=t,**score(y,d)))
                del y
    objective=mean(v["objective"] for v in rows)
    print(p,i,objective,flush=True)
    return dict(group="cal",prior=p,index=i,config=asdict(rule),rows=rows,objective=objective,work_units=len(rows)*64)


def gains(p,i):
    return run(p,i,False)


def tune(p,i):
    success("train",16)
    return run(p,i,True)


def calibration_files():
    q=read(R/"tune/queue.json")
    assert q["finished"]
    all_names={f"tune{k}_{i}" for k in PRIORS for i in range(len(MIX))}
    pending={v["name"] for v in q["jobs"] if v["status"]!="done"}
    assert {v["name"] for v in q["jobs"]}==all_names
    if pending:
        recovered=success("tune-r1",len(pending))
        assert q["finished"]<recovered["registered"]
        assert {v["name"] for v in recovered["jobs"]}==pending
    out={}
    for name in sorted(all_names):
        folder="tune-r1" if name in pending else "tune"
        obj=read(R/f"{folder}/{name}.json")["result"]
        assert obj["group"]=="cal" and obj["config"]==asdict(reset(obj["prior"],obj["index"]))
        assert len(obj["rows"])==8
        if folder=="tune" and pending:
            assert obj["config"]["missed"]<1.
        out[name]=folder
    return out


def choose(phase):
    assert phase in ("gain","tune")
    if phase=="gain":
        success(phase,16)
        mapping={}
    else:
        mapping=calibration_files()
    selected={}
    for prior in PRIORS:
        names=[f"{phase}{prior}_{i}" for i in range(8)]
        rows=[read(R/mapping.get(name,phase)/(name+".json"))["result"] for name in names]
        best=min(rows,key=lambda q:(q["objective"],q["index"]))
        selected[prior]=dict(index=best["index"],config=best["config"],scores=[r["objective"] for r in rows])
    persist("gain" if phase=="gain" else "fusion",dict(values=selected,seeds=CAL_SEEDS,source="cal",mapping=mapping,
                script=digest(W/"src/calibrate7.py")))
    print("SELECTION",phase,selected,flush=True)


if __name__=="__main__":
    choose(sys.argv[1])
