"""Read-only parent interfaces and single device baselines, strictly before confirmation."""
import os
from pathlib import Path
import torch
import numpy as np
from gate32 import R,S,W,digest,read
from world4 import strict
import core32 as C
from volume13 import Chamber,Mesh3,reference,masks
from scenes13 import generate3
from material10 import VolumeTransformer
from pilot7 import packets,elapsed
from observer7 import prior_view
from trial7d import build
from revision8 import advance
from raster9 import captured
from trial8r import networks
from optical9 import simulate

WX,SW,REV,DL=[Path(os.environ[k]) for k in ("WX","SXW","REV","DL")]
PARENT="a09e50f99b8c5aaa0a388bdd5910501f276b65197c50fc408786ac259315b22d"
CORRECTION="aec6480ec64be47e9cd5a4ed98ebb098e2032b40b80f76ba4601eb94ef731bf8"
PREVIOUS="4905e9e6ece97238a1bb882129b290dbf1585613dfbc3a3c25b610a0d8415fc3"
SEEDS=tuple(range(101,109))
POLICY=(1.,.24)
DATA={"fit":512,"cal":64,"dev":64}


def parents(full=False):
    for work,seal in [(WX,PARENT),(REV,CORRECTION)]:
        path=work/"records/lock.json"
        assert digest(path)==seal
        spec=read(path)
        for f,h in spec["programs"].items():
            assert digest(work/f)==h
    assert tuple(spec["policy"])==POLICY and spec["parent"]==PARENT
    q=read(WX/"records/lock.json")
    assert digest(WX/"records/prepared.json")==q["prepared"]
    assert spec["weights"]==q["weights"] and len(q["weights"])==40
    if full:
        for k,h in q["weights"].items():
            assert digest(SW/"models"/k)==h
        assert digest(Path(os.environ["A89"])/"physon-ft8-10-final.zip")==PREVIOUS
        assert read(DL/"records/package.json")["sha"]==PREVIOUS
    return q


def prior2(g,i=0,n=64):
    assert g in DATA and 0<=i<i+n<=DATA[g] and i%16==n%16==0
    index=read(WX/"records/prepared.json")["files"]
    chunks=[]
    for j in range(i,i+n,16):
        f=SW/f"work/{g}_{j:04d}.pt"
        assert digest(f)==index[f.name]["sha"]
        chunks.append(C.pack(f))
    return {k:torch.cat([t[k] for t in chunks]).cuda() for k in chunks[0]}


def solid(seed):
    f=SW/f"models/volume_{seed}.pt"
    assert digest(f)==parents()["weights"][f.name]
    net=VolumeTransformer()
    net.load_state_dict(C.pack(f),strict=True)
    return net.cuda().eval().requires_grad_(False)


def timed(call,n):
    C.now()
    torch.cuda.reset_peak_memory_stats()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start=C.now()
    a.record()
    y=call()
    b.record()
    sec=C.now()-start
    return y,dict(seconds=sec,gpu_ms=a.elapsed_time(b),peak=torch.cuda.max_memory_allocated()/2**20,n=n,rate=n/sec)


@torch.no_grad()
def baseline(stage):
    assert not (R/"lock.json").exists()
    strict()
    parents(stage==13)
    start=C.now()
    if stage<=12:
        m,base,paths=build(101)
        entry=paths["HR"]
        if stage==12:
            net=networks(101)["VD"]
    else:
        m=Mesh3("cuda")
        net=solid(101)
    first=C.now()
    rows=[]
    for j in range(4):
        init=C.now()
        if stage<=12:
            d=prior2("dev" if j==0 else "fit",max(j-1,0)*64)
            view=prior_view(d)
            if stage==11:
                seq=packets(m,d,True)
                call=lambda:advance(m,base,entry,view,seq,POLICY,True)
            else:
                frames,_=captured(d["x"],2026140100+j)
                call=lambda:simulate(m,base,entry,view,frames,net,"VD")
        else:
            n=64 if stage==13 else 16
            z=generate3(m,stage,"dev" if j==0 else "fit",max(j-1,0)*n,n)
            if stage==13:
                state=z["public"]
            else:
                from volume13 import hypotheses
                state=hypotheses(m,z["public"])
            call=lambda:Chamber(m,state,net).finish()
        prep=C.now()-init
        y,p=elapsed(call)
        assert p["n"]==64 and p["finite"] and not any(p["violations"])
        rows.append(dict(**p,prepare_s=prep,warmup=j==0))
        if stage==13 and j==0:
            from dynamics10 import evolve
            ref=evolve(m,{k:v for k,v in state.items() if k!="absent"},net)
            assert all(torch.equal(y[k],ref[k]) for k in ("x","v","energy","first","contact","impulse","hit"))
        print("BASE",stage,j,round(p["seconds"],4),round(p["rate"],2),flush=True)
        del y
    elapsed_s=C.now()-start
    return dict(stage=stage,rows=rows,setup_s=first-start,elapsed_s=elapsed_s,
                source="dev+fit",parity=stage==13,conditions_per_batch=16 if stage==14 else 64,
                rate=192/sum(p["seconds"] for p in rows[1:]),work_units=256)
