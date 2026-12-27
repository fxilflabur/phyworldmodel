"""Blind panels are created only after program, calibration and weight hashes are sealed."""
import os
import sys
import hashlib
from pathlib import Path
import torch
import numpy as np
from gate32 import R,W,S,digest,read,persist,success
from base14 import C,strict,parents,CORRECTION,PARENT,PREVIOUS
from plan14 import SHEET,GROUPS,SIZES,STARTS,CONFIG,SOURCES,ARMS,SEEDS,RANDOM,EXP
from scenes13 import generate3,Mesh3,SEED
from cache14 import jpeg
from camera9 import CameraFrame,SEQ
from raster9 import captured
from rig13 import Rig,take_images
from datax import schedule,check_answer,Reference
from inputs7 import materials


def lock():
    parents(True)
    for name,n in (("base",4),("devcache-r1",3),("cache",40),("pilot",4),("fit",32),("tune",26),
                   ("guard",8),("sparse",12)):
        success(name,n)
    prev=read(R/"devcache/queue.json")
    assert [r["name"] for r in prev["jobs"] if r["status"]=="done"]==["cache11_0"]
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    s=read(R/"strategy.json")
    extra=read(R/"sparse.json")
    assert extra["parent"]==digest(R/"strategy.json")
    assert s["source"]=="fit+dev+cal" and extra["source"]=="cal"
    for v in (11,12,13,14):
        for seed in (101,102):
            r=read(R/f"guard/guard{v}_{seed}.json")["result"]
            assert r["status"]=="PASS" and r["source"]=="dev" and r["settings"]==extra["parent"]
    for name,h in s["weights"].items():
        assert digest(S/"models"/name)==h
    assert len(s["weights"])==40
    programs={str(f.relative_to(W)):digest(f) for top in ("src","protocol") for f in (W/top).glob("*") if f.is_file()}
    assert programs["src/launch.py"]=="6e9695ebf4238210d06785df9eca43043dd1472b261b0360bb661ad738ee57c1"
    persist("lock",dict(programs=programs,parents=[PARENT,CORRECTION,PREVIOUS],settings=dict(s["settings"],selective=extra["settings"]),
                        primary=extra["parent"],sparse=digest(R/"sparse.json"),weights=s["weights"],seeds=SEEDS,
                        groups=GROUPS,sizes=SIZES,sources=SOURCES,stage2=[STARTS,CONFIG],stage3=SEED,paths=ARMS,
                        steps=EXP,draws=50000,random=RANDOM))
    print("SEALED",digest(R/"lock.json"),len(programs),flush=True)


def sealed(full=False):
    q=read(R/"lock.json")
    assert q["primary"]==digest(R/"strategy.json") and q["sparse"]==digest(R/"sparse.json")
    for k,v in q["programs"].items():
        assert digest(W/k)==v,k
    if full:
        parents(True)
        for name,h in q["weights"].items():
            assert digest(S/"models"/name)==h
    return q


def transfer(d,device):
    return {k:transfer(v,device) if isinstance(v,dict) else v.to(device) for k,v in d.items()}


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


def image_hash(frames):
    h=hashlib.sha256()
    for p in frames:
        h.update(p.rgb.cpu().numpy().tobytes())
        h.update(p.z.cpu().numpy().astype("<u2").tobytes())
    return h.hexdigest()


def write(stage,j,what,blob):
    f=S/f"data/{what}{stage}_{j}.pt"
    C.store(f,transfer(blob,"cpu"))
    return dict(name=f.name,sha=digest(f),bytes=f.stat().st_size)


@torch.no_grad()
def source(stage,j):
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
        d=generate3(m,stage,group,i,count)
        ready=C.now()
        images=take_images(Rig(m),d["truth"],stage,group,j)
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
            meta=read(R/f"new/source{stage}_{j}.json")["result"]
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


def fetch(stage,j,kind="world"):
    f=S/f"data/{kind}{stage}_{j}.pt"
    q=read(R/"panel.json")
    assert q["lock"]==digest(R/"lock.json") and q["files"][f.name]["sha"]==digest(f)
    return transfer(C.pack(f),"cuda")


def camera(j):
    z=fetch(11,j,"camera")
    inputs=[[CameraFrame(t,z[key][:,i].contiguous(),z["depth"][:,i].contiguous()) for i,t in enumerate(SEQ)]
            for key in ("rgb","jpeg")]
    return inputs[0],inputs[1],z["mask"]


if __name__=="__main__":
    {"lock":lock,"panel":seal_panel,"check":sealed}[sys.argv[1]]()
