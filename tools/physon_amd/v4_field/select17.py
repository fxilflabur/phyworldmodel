"""Collect and choose using the dedicated calibration groups only."""
from pathlib import Path
import torch
import numpy as np
from gate32 import W,S,R,digest,read,success,persist
from prepare17 import receipt,DEV,BLOCKS,dataset
from origin17 import C,SEEDS,strict,build,prior2,packets,prior_view,solid,motion,pictures,timed,check
from families import make15,make16
from rig13 import Rig
from volume13 import Mesh3
from local15 import run15
from matter16 import Interior
from probe16 import pictures16,observe16
from inverse16 import decode
from support17 import run17,event_grid
from metrics17 import stat15,force17,means
from paper import split,STARTS
from inputs7 import materials
from train17 import load,PATHS,EPOCHS
from policy17 import POLICY15,TEMP,THRESHOLD,GRID17,LENGTHS,DEVSEEDS,choose15,choose16,choose17


def prior_stats():
    d=dataset(16)
    return dict(mean=d["field"].double().mean(0).float(),sd=d["field"].double().std(0).float(),
                missing=d["gap"].double().mean(0).float())


def priors(device="cuda"):
    return {k:torch.tensor(v,device=device,dtype=torch.float32) for k,v in read(R/"strategy.json")["prior"].items()}


def sheet(group):
    d=prior2(group)
    j,config=split(group)
    d["true_k"]=materials(STARTS[j]+np.arange(64),config)[...,0].cuda()
    return d


def local(index):
    m=Mesh3("cuda")
    rig=Rig(m)
    d=make15(m,"cal",0,64)
    views=pictures(rig,d["truth"],15,"cal",0)
    mode,gain=POLICY15[index]
    out=[]
    for seed in DEVSEEDS:
        y=run15(rig,solid(seed),motion(seed),load(15,seed),d["prior"],views,mode,gain)
        v,names,_=stat15(m,y,d)
        out.append(dict(seed=seed,**means(v,names)))
        del y
    return out,128


def internal(index):
    m=Mesh3("cuda")
    rig=Rig(m)
    geom=Interior(m)
    d=make16(m,"cal",index*32,32,False)
    images,res=pictures16(geom,rig,d,"cal",index*32)
    out=[]
    for seed in DEVSEEDS:
        x=observe16(geom,rig,d["prior"],solid(seed),images)
        net=load(16,seed)
        mu,sd,logit=net(x)
        scores=[]
        f1=[]
        truth=d["gap"]
        for t in TEMP:
            p=(logit/t).sigmoid()
            scores.append(float((p-truth.float()).square().mean()))
            f1.append([float((2.*((p>=k)&truth).sum())/((p>=k).sum()+truth.sum()).clamp_min(1)) for k in THRESHOLD])
        out.append(dict(seed=seed,mse=float((mu-d["material"]).square().mean()),brier=scores,f1=f1))
    return out,128


def support(index):
    assert event_grid()==GRID17
    d=sheet("cal")
    view=prior_view(d)
    arm="kv" if index<len(GRID17) else ("LATCH" if index==len(GRID17) else "HR")
    setting=GRID17[index] if arm=="kv" else None
    rows=[]
    for seed in DEVSEEDS:
        m,base,methods=build(seed)
        net=load(17,seed,"kv") if arm=="kv" else None
        for mode in ("X","XB"):
            seq=packets(m,d,mode=="XB")
            y=run17(m,base,methods["HR"],view,seq,arm,net,setting)
            raw,names,_=force17(m,y,d)
            rows.append(dict(seed=seed,mode=mode,**means(raw,names)))
            del y
    return rows,256


@torch.no_grad()
def evaluate(stage,index):
    strict()
    assert not (R/"lock.json").exists() and 0<=index<LENGTHS[stage]
    fn={15:local,16:internal,17:support}[stage]
    (rows,n),perf=timed(lambda:fn(index),256 if stage==17 else 128)
    return dict(stage=stage,index=index,source="cal",rows=rows,profile=perf,work_units=n)


def record(stage,i):
    phase="tune0" if not i else "tune"
    return read(R/phase/f"tune{stage}_{i}.json")["result"]


def choose():
    check(True)
    for k,n in (("base",3),("init",3),("cache",98),("pilot",3),("fit",24),("tune0",3),("tune",sum(LENGTHS.values())-3)):
        success(k,n)
    assert not (R/"lock.json").exists()
    index={}
    weights={}
    options={}
    scores={}
    for stage in (15,16,17):
        for j in range(BLOCKS[stage]+DEV[stage]):
            a=receipt(stage,j)
            path=S/"work"/a["name"]
            assert a["source"] in ("dev","fit") and a["sha"]==digest(path)
            index[path.name]=a["sha"]
        for seed in SEEDS:
            a=read(R/f"fit/fit{stage}_{seed}.json")["result"]
            for k in PATHS[stage]:
                z=a["models"][k]
                assert z["best"]==min(t[1] for t in z["loss"])==z["loss"][z["choice"]-1][1]
                assert digest(S/"models"/z["name"])==z["sha"]
                weights[z["name"]]=z["sha"]
        cases=[record(stage,i) for i in range(LENGTHS[stage])]
        assert all(c["source"]=="cal" for c in cases)
        options[stage],scores[stage]={15:choose15,16:choose16,17:choose17}[stage](cases)
    fields={}
    gaps={}
    for j in range(2,66):
        f=C.pack(S/f"work/learn16_{j}.pt")
        fields[j]=f["field"]
        gaps[j]=f["gap"]
    field=torch.cat(list(fields.values())).double()
    prior=dict(mean=field.mean(0).float().tolist(),sd=field.std(0).float().tolist(),
               missing=torch.cat(list(gaps.values())).double().mean(0).float().tolist())
    assert len(set(weights.values()))==48 and len(index)==101
    persist("strategy",dict(weights=weights,features=index,settings=options,scores=scores,prior=prior,
                           code=digest(Path(__file__)),source="fit+dev+cal"))
    print("SELECTED",options,flush=True)
    print("CONSTRAINTS",sorted(scores[17])[:6],flush=True)


if __name__=="__main__":
    choose()
