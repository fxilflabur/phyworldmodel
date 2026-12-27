"""A fresh paired population, recorded only once. No updates to first-wave programs."""
import os
import sys
import numpy as np
import torch
import hashlib
from gate32 import W,S,R,persist,digest,read,success
from base14 import C,strict,parents,Mesh3
from calibrate14 import original,make3,exposures,PARENT,CAL,TEST,TRIALS
from plan14 import SOURCES,assignment,EXP
from rules14 import STARTS,CONFIG,SIZES,GROUPS,SEEDS,ARMS,RNG,REPS
from confirm14 import image_hash,write
from datax import schedule,Reference,check_answer
from inputs7 import materials
from raster9 import captured
from rig13 import Rig
from cache14 import jpeg


def lock():
    parent=original()
    parents(True)
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    success("warm",4)
    success("choose",sum(TRIALS.values())-4)
    success("practice",4)
    options=read(R/"options.json")
    assert options["source"]=="calibration" and options["split"]==CAL!=TEST
    assert options["parent"]==PARENT
    ids={str(f.relative_to(W)):digest(f) for top in ("src","protocol") for f in (W/top).glob("*") if f.is_file()}
    persist("lock",dict(parent=PARENT,weights=parent["weights"],settings=options["chosen"],
              options=digest(R/"options.json"),programs=ids,seeds=SEEDS,paths=ARMS,counts=SIZES,
              sheet=[STARTS,CONFIG],volume=TEST,sources=SOURCES,steps=EXP,draws=REPS,random=RNG))
    print("RECHECK LOCK",digest(R/"lock.json"),len(ids),flush=True)


def sealed(full=False):
    q=read(R/"lock.json")
    parent=original()
    assert q["parent"]==PARENT and q["weights"]==parent["weights"]
    assert q["options"]==digest(R/"options.json")
    for path,h in q["programs"].items():
        assert digest(W/path)==h
    return q


def sheet(group,i):
    j=GROUPS.index(group)
    config=schedule(CONFIG+j,SIZES[j])
    if group=="low":
        config["strain_rates"]=np.random.default_rng(CONFIG+3).uniform(.018,.030,64).astype(np.float32)
    sigma=.35 if group=="stress" else .25
    m=C.Mesh()
    sim=Reference(m)
    pieces=[]
    for start in range(i,i+64,16):
        params={k:v[start:start+16] for k,v in config.items()}
        ids=STARTS[j]+np.arange(start,start+16)
        d=sim.simulate_batch(ids,hetero=sigma,**params)
        mat=materials(ids,params,sigma)
        check_answer(m,d,dict(k=mat[...,0],crit=mat[...,1]))
        assert torch.equal(torch.einsum("nj,bkj->bnk",m.ref,d["A"]),d["axis"])
        val={k:d[k].cpu().clone() for k in ("A","axis","rate","ramp")}
        val.update(x=d["x"][:,::4].contiguous().cpu(),v=d["v"][:,::4].contiguous().cpu(),first=d["first"].cpu(),
                   mode=torch.tensor(params["load_modes"]))
        pieces.append(val)
    ans={k:torch.cat([q[k] for q in pieces]).cuda() for k in pieces[0]}
    noise=np.empty((64,4,C.N,2),np.float32)
    seen=np.empty((64,4,C.N),bool)
    probe=np.empty((64,4,C.E),bool)
    for k in range(64):
        rng=np.random.default_rng([CONFIG+10+j,i+k])
        seen[k]=rng.random((4,C.N))<(.4 if group=="stress" else .6)
        noise[k]=rng.normal(0.,.0016 if group=="stress" else .0008,(4,C.N,2))
        probe[k]=rng.random((4,C.E))<.5
    ans.update(noise=torch.as_tensor(noise,device="cuda"),seen=torch.as_tensor(seen,device="cuda"),
               probe=torch.as_tensor(probe,device="cuda"))
    return ans


@torch.no_grad()
def generate(stage,j):
    strict()
    sealed()
    group,i=SOURCES[stage][j]
    start=C.now()
    count=16 if stage==14 else 64
    if stage==11:
        d=sheet(group,i)
        ready=C.now()
        images,mask=captured(d["x"],(CONFIG+20+GROUPS.index(group))*1000+i,group=="stress")
        step=C.now()
        quality=35 if group=="stress" else 65
        lossy,n,h=jpeg(images,quality)
        end=C.now()
        sensor=dict(rgb=torch.stack([v.rgb for v in images],1),jpeg=torch.stack([v.rgb for v in lossy],1),
                    depth=torch.stack([v.depth for v in images],1),mask=mask)
        meta=dict(quality=quality,encoded=n,sensor=h,codec_s=end-step,source=STARTS[GROUPS.index(group)]+i)
        layout=d["mode"]
    else:
        m=Mesh3("cuda")
        d=make3(m,stage,group,i)
        ready=C.now()
        images=exposures(Rig(m),d,stage,group,i)
        step=C.now()
        meta=dict(sensor=image_hash(images),codec_s=0.,contact=int((d["truth"]["hit"]<=160).sum()),
                  events=int(((d["truth"]["first"]>0)&(d["truth"]["first"]<=160)).sum()))
        assert meta["contact"]==(0 if group=="miss" else 64)
        layout=d["layout"]
        if stage==14:
            for a in (images[0].rgb,images[0].z):
                cube=a.unflatten(0,(-1,4))
                assert (cube==cube[:,:1]).all()
            meta.update(initial_identical=True)
        end=C.now()
    outputs=[write(stage,j,"world",d)]
    if stage==11:
        outputs.append(write(stage,j,"camera",sensor))
    stop=C.now()
    return dict(stage=stage,group=group,start=i,count=count,work_units=64,files=outputs,generate_s=ready-start,
                image_s=step-ready,write_s=stop-end,total_s=stop-start,layout=np.bincount(layout.cpu().numpy(),minlength=6).tolist(),**meta)


def seal_panel():
    lock=sealed(True)
    q=success("new",sum(map(len,SOURCES.values())))
    assert q["registered"]>lock["at"]
    index={}
    tally={}
    units=0
    for stage,items in SOURCES.items():
        tally[stage]={}
        for j,(group,i) in enumerate(items):
            meta=read(R/f"new/sourceR{stage}_{j}.json")["result"]
            assert meta["group"]==group and meta["start"]==i and meta["stage"]==stage
            assert meta["count"]==(16 if stage==14 else 64)
            for f in meta["files"]:
                assert f["name"] not in index and digest(S/"data"/f["name"])==f["sha"]
                index[f["name"]]=f
            tally[stage].setdefault(group,np.zeros(6,int))
            tally[stage][group]+=np.array(meta["layout"])
            units+=meta["count"]
        for k,v in tally[stage].items():
            n={"main":256,"low":64,"miss":64,"stress":128}[k]
            assert v.tolist()==([0]*4+[64,64] if k=="stress" and stage!=11 else [n//4]*4+[0,0])
            tally[stage][k]=v.tolist()
    assert len(index)==49 and units==1344
    persist("panel",dict(files=index,layout=tally,independent=units,worlds=2688,lock=digest(R/"lock.json")))
    print("PANEL",units,len(index),sum(f["bytes"] for f in index.values()),flush=True)


def jobs(phase):
    if phase=="new":
        out=[(f"sourceR{s}",i,100-j if i==0 else (4 if s==11 else 2))
              for j,s in enumerate((13,14,11)) for i in range(len(SOURCES[s]))]
    else:
        assert phase=="score"
        out=[(f"scoreR{s}",i,110-j if i==0 else {11:11,12:7,13:5,14:5}[s]*len(assignment(s,i)[1]))
              for j,s in enumerate((13,14,11,12)) for i in range(32 if s==14 else 16)]
    return sorted(out,key=lambda v:-v[-1])


if __name__=="__main__":
    phase=sys.argv[1]
    if phase in ("new","score"):
        import pool14
        pool14.matrix=jobs
        pool14.run(phase)
    else:
        {"lock":lock,"panel":seal_panel,"check":sealed}[phase]()
