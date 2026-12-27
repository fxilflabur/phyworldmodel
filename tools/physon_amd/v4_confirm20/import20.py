"""Read only unconditional signed checkpoints of the original experiment."""
from pathlib import Path
import os
import torch
from gate32 import R,W,S,read,digest
from parents20 import C,SEEDS,strict,timed,baseline_model,ancestors as check,components,previous,network,solid
from learn20 import make,filename
from families20 import geometry
import families20
import sheets20

XFER,XDATA,KLAB=[Path(os.environ[k]) for k in ("XFER","XDATA","KLAB")]
PRIMARY="61cd96812e07ff77bb7abdf729083ee6d5e35325c57161eef88970f5611c84f5"
KIT="93289983aad181287f8d3e9afdb659eb9c20910917c25f93406df12f5a83a038"
SPACE=2026232000
DATA2=2026234200
NUMBERS=(3910000,3920000,3930000,3940000,3950000,3960000,3970000)
families20.SPACE=SPACE
sheets20.DATA2=DATA2
sheets20.SIZES=(1536,256,512,1024,64,256,64)
sheets20.IDS=NUMBERS


def previous_lock(full=False):
    check(full)
    f=XFER/"records/lock.json"
    assert digest(f)==PRIMARY
    z=read(f)
    assert all(digest(XFER/p)==h for p,h in z["programs"].items())
    assert read(KLAB/"records/package.json")["sha"]==KIT
    if full:
        assert digest(Path(os.environ["OUTPUT"])/"physon-ft18-20-complete.zip")==KIT
        for k,h in z["weights"].items():
            assert digest(XDATA/"models"/k)==h
    return z


def parent(part,seed):
    f=XDATA/"models"/filename(part,seed)
    assert digest(f)==previous_lock()["weights"][f.name]
    net=make(part,seed)
    net.load_state_dict(C.pack(f),strict=True)
    return net.eval().requires_grad_(False)


def models(part,seed):
    if part=="A":
        m,opt=components(seed)
        m.update(local=network(15,seed,"node"),gate=parent("A",seed),pre=opt)
        return m
    if part=="B":
        return dict(net=solid(seed),field=parent("B",seed),evidence=parent("E",seed),hazard=parent("V",seed))
    m=baseline_model("P",seed)
    m[-1]["calibrated"]=parent("P",seed)
    return m
