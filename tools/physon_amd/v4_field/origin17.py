"""Immutable parent interfaces and one warmed full-shape baseline per direction."""
import torch
import numpy as np
import os
from pathlib import Path
from gate32 import R,W,S,digest,read
from base14 import C,build,packets,prior2,prior_view,advance,POLICY,parents,solid,timed
from calibrate14 import original,network,FUS,SFU
from world4 import strict
from observer13 import predict
from audit14 import Gain
from matter16 import Interior
from families import make15,make16,GROUPS
from volume13 import Mesh3,DATES
from rig13 import Rig,raster
from pilot7 import elapsed

PARENT="e19295862d82ff3edf1fa86cbd97c5e421fc46c469d9ec3bd3b44122156e62ba"
RETEST="3913b222657972f190c6fccb3a6c0b9db589fadc6b17b9e336b0a03171e4c871"
KIT="6a5aec1b9504144115bd1785ebf7a00fd29a0224ebc361dde586f32b6448c1cd"
BR=Path(os.environ["BR"])
SEEDS=tuple(range(101,109))


def check(full=False):
    spec=original()
    assert digest(FUS/"records/lock.json")==PARENT
    assert digest(BR/"records/lock.json")==RETEST
    assert read(BR/"records/lock.json")["parent"]==PARENT
    assert digest(W/"src/launch.py")=="6e9695ebf4238210d06785df9eca43043dd1472b261b0360bb661ad738ee57c1"
    if full:
        parents(True)
        assert digest(Path(os.environ["PUB"])/"physon-ft11-14-complete.zip")==KIT
        for k,h in spec["weights"].items():
            assert digest(SFU/"models"/k)==h
    return spec["settings"]


def pictures(rig,y,stage,group,start):
    key=2_700_000_000+stage*1_000_000+GROUPS.index(group)*20000+start*4
    return [raster(rig,y["x"][:,s//4],s,key+j,group=="stress",2 if stage==16 else 1)
            for j,s in enumerate(DATES)]


def motion(seed):
    return Gain(network(13,seed),check()["velocity"])


@torch.no_grad()
def baseline(stage,seed):
    assert not (R/"lock.json").exists() and seed==101
    strict()
    start=C.now()
    check(stage==15)
    if stage in (15,16):
        m=Mesh3("cuda")
        rig=Rig(m)
        net=solid(seed)
        first=motion(seed)
        interior=Interior(m)
    else:
        m,base,methods=build(seed)
    ready=C.now()
    logs=[]
    for j in range(4):
        tick=C.now()
        group="dev" if j==0 else "fit"
        idx=max(j-1,0)
        if stage==15:
            d=make15(m,group,idx*64,64)
            images=pictures(rig,d["truth"],15,group,idx*64)
            call=lambda:predict(rig,net,first,d["prior"],images,"multi")
        elif stage==16:
            d=make16(m,group,idx*32,32)
            f=torch.full_like(d["material"],.5)
            missing=torch.zeros_like(d["gap"])
            call=lambda:interior.chamber(d["prior"],net,f,missing).finish()
        else:
            d=prior2(group,idx*64)
            p=prior_view(d)
            packets17=packets(m,d,True)
            call=lambda:advance(m,base,methods["HR"],p,packets17,POLICY,True)
        prep=C.now()-tick
        y,perf=elapsed(call)
        assert perf["finite"] and perf["n"]==64 and not any(perf["violations"])
        logs.append(dict(**perf,preparation_s=prep,warm=j==0))
        del y
    print("BASE",stage,"rate",192/sum(q["seconds"] for q in logs[1:]),flush=True)
    return dict(stage=stage,source="dev+fit",setup=ready-start,work_units=256,rows=logs,
                speed=192/sum(q["seconds"] for q in logs[1:]),elapsed=C.now()-start)
