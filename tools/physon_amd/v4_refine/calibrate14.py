"""Use frozen networks on non-test scenes only. Scoring uses another namespace."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from gate32 import W,S,R,digest,read,persist,success
from base14 import strict,prior2,build,prior_view,packets,advance,solid,POLICY,timed,C
from fit14 import HEAD,filename
from memory11 import propagate
from cache14 import jpeg,captured
from optical9 import simulate
from trial8r import networks
from restore12 import rollout12
from adjust14 import FORCE,SENSOR,CONTACT,POST,forecast11,forecast12,Engagement,pool
from audit14 import Gain
from metrics14 import score11,score12,score13,cost
from rig13 import Rig,raster
from volume13 import DATES,Mesh3,expand
from scenes13 import generate3
import scenes13
from observer13 import predict
from belief14 import bank

FUS,SFU=[Path(os.environ[k]) for k in ("FUS","SFU")]
PARENT="e19295862d82ff3edf1fa86cbd97c5e421fc46c469d9ec3bd3b44122156e62ba"
CAL=2026153091
TEST=2026153000
TRIALS={11:len(FORCE)+1,12:len(SENSOR)+1,13:len(CONTACT)+1,14:4}


def original():
    path=FUS/"records/lock.json"
    assert digest(path)==PARENT
    record=read(path)
    for k,v in record["programs"].items():
        assert digest(FUS/k)==v
    return record


def network(stage,seed,mode="main"):
    name=filename(stage,seed,mode)
    path=SFU/"models"/name
    assert digest(path)==original()["weights"][name]
    net=HEAD[stage]()
    net.load_state_dict(C.pack(path))
    return net.eval().requires_grad_(False).cuda()


def make3(m,stage,group,start,cal=False):
    # Override the namespace only in this process and restore it before returning.
    old=scenes13.SEED
    scenes13.SEED=CAL if cal else TEST
    try:
        return generate3(m,stage,group,start,16 if stage==14 else 64)
    finally:
        scenes13.SEED=old


def exposures(rig,state,stage,group,start,cal=False):
    source=(2200000000 if not cal else 2210000000)+stage*100000+start*10
    source+=dict(cal=0,main=10000,miss=20000,stress=30000)[group]
    return [raster(rig,state["truth"]["x"][:,t//4],t,source+k,group=="stress",4 if stage==14 else 1)
            for k,t in enumerate(DATES)]


def run11(index):
    d=prior2("cal")
    view=prior_view(d)
    logs=[]
    for seed in (101,102):
        m,base,paths=build(seed)
        entry=paths["HR"]
        model=network(11,seed)
        for mode in ("X","XB"):
            seq=packets(m,d,mode=="XB")
            args=(m,base,entry,view,seq)
            y=advance(*args,POLICY,True) if index==len(FORCE) else forecast11(*args,model,FORCE[index])
            assert not y["violations"].any() and not (y["cause"]==3).any()
            logs.append(dict(seed=seed,mode=mode,**cost(*score11(y,d))))
            del y
    return logs,256


def run12(index):
    d=prior2("cal")
    view=prior_view(d)
    frames,mask=captured(d["x"],2026131201)
    clip,_,_=jpeg(frames,65)
    logs=[]
    for seed in (101,102):
        m,base,methods=build(seed)
        args=m,base,methods["HR"],view
        if index==len(SENSOR):
            y=simulate(*args,frames,networks(seed)["V"],"V")
        else:
            y=forecast12(*args,clip,network(12,seed,"V"),SENSOR[index])
        logs.append(dict(seed=seed,mode="V",**cost(*score12(y,d,mask,"V"))))
    return logs,128


def run13(index,settings):
    m=Mesh3("cuda")
    rig=Rig(m)
    d=make3(m,13,"cal",0,True)
    series=exposures(rig,d,13,"cal",0,True)
    logs=[]
    for seed in (101,102):
        observer=Gain(network(13,seed),settings["velocity"])
        if index<len(CONTACT):
            observer=Engagement(observer,CONTACT[index])
        y=predict(rig,solid(seed),observer,d["public"],series)
        assert not y["violations"].any()
        logs.append(dict(seed=seed,mode="3D",**cost(*score13(y,d["truth"]))))
    return logs,128


def run14(index,settings):
    m=Mesh3("cuda")
    rig=Rig(m)
    group="cal" if index<2 else "stress"
    i=(index%2)*16
    d=make3(m,14,group,i,True)
    frames=exposures(rig,d,14,group,i,True)
    p=d["public"]
    prior=expand(dict(p,v=p["v"]+d["bias"]),4)
    label=torch.arange(4,device=m.device).repeat(16)
    logs=[]
    for seed in (101,102):
        observer=Gain(network(13,seed),settings["velocity"])
        y,e=bank(rig,solid(seed),prior,frames,network(14,seed),settings["learned"],observer)
        p=torch.stack([pool(e,setting)[:,-1] for setting in POST],0)
        loss=-p[:,torch.arange(len(label),device=m.device),label].clamp_min(1e-9).log().mean(1)
        acc=(p.argmax(-1)==label[None]).float().mean(1)
        logs.append(dict(seed=seed,group=group,loss=loss.tolist(),accuracy=acc.tolist()))
    return logs,512


@torch.no_grad()
def calibrate(stage,index):
    strict()
    assert not (R/"lock.json").exists() and 0<=index<TRIALS[stage]
    settings=original()["settings"]
    fn={11:run11,12:run12,13:run13,14:run14}[stage]
    def work():
        if stage>=13:
            return fn(index,settings)
        return fn(index)
    (rows,n),timing=timed(work,{11:256,12:128,13:128,14:512}[stage])
    return dict(stage=stage,index=index,origin="calibration",seeds=[101,102],rows=rows,timing=timing,work_units=n)


def select():
    success("warm",4)
    success("choose",sum(TRIALS.values())-4)
    assert not (R/"lock.json").exists()
    from rules14 import choose
    values={}
    for stage,n in TRIALS.items():
        values[stage]=[]
        for index in range(n):
            phase="warm" if not index else "choose"
            a=read(R/phase/f"calR{stage}_{index}.json")["result"]
            assert a["origin"]=="calibration" and a["seeds"]==[101,102]
            values[stage].append(a["rows"])
    indices,criteria=choose(values)
    grid={11:FORCE,12:SENSOR,13:CONTACT,14:POST}
    picked={k:grid[k][i] for k,i in indices.items()}
    persist("options",dict(parent=PARENT,predeclared_grid=grid,chosen=picked,index=indices,
             costs=criteria,source="calibration",program=digest(Path(__file__)),split=CAL))
    print("OPTIONS",indices,picked,flush=True)
    for stage,i in indices.items():
        print("CHOICE",stage,i,criteria[stage][i],flush=True)


if __name__=="__main__":
    select()
