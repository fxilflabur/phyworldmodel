"""Hard lock before test generation. One GPU queue can service three independent directions."""
import os
import sys
from pathlib import Path
import torch
import numpy as np
import core32 as C
from gate32 import W,S,R,read,persist,digest,success
from paper import PARENT,RELEASE,SEEDS,TEST,collect,parent
from volume_data import VOLUMES
from evaluate2 import PATH8,PATH9
from evaluate10 import ARMS
from state8 import GRID

CODES={"FT8":PATH8,"FT9":PATH9,"FT10":ARMS}


def assignment(job):
    assert 0<=job<16
    return SEEDS[job%8],tuple(range(4)) if job<8 else (4,5,6)


def lock():
    parent(True)
    for phase,n in (("first",1),("prepare",9),("fit",24),("guard",6)):
        success(phase,n)
    for k in (8,9,10):
        phase="pilot-r1" if k==10 and (R/"pilot-r1").exists() else "pilot"
        assert read(R/f"{phase}/probe{k}_101.json")["result"]["status"]=="PASS"
        for seed in (101,102):
            z=read(R/f"guard/qual{k}_{seed}.json")["result"]
            assert z["source"]=="dev" and z["status"]=="PASS"
    prep=read(R/"prepared.json")
    assert digest(W/"src/paper.py")==prep["script"]
    for k,v in prep["files"].items():
        assert digest(S/"work"/k)==v["sha"]
    cfg=read(R/"strategy.json")
    conf=cfg["confidence"]
    assert conf["index"]==int(np.argmin(conf["cost"])) and list(GRID[conf["index"]])==conf["values"]
    for k,h in cfg["models"].items():
        assert digest(S/"models"/k)==h
    assert not any((S/"data").iterdir()) and not any((S/"stats").iterdir())
    scripts={str(f.relative_to(W)):digest(f) for part in ("src","protocol") for f in (W/part).glob("*") if f.is_file()}
    persist("lock",dict(parent=PARENT,release=RELEASE,programs=scripts,seeds=SEEDS,paths=CODES,
                        prepared=digest(R/"prepared.json"),strategy=digest(R/"strategy.json"),
                        weights=cfg["models"],paper=TEST,volume=VOLUMES,boot=50000,
                        random=[2026128150,2026129150,2026130150],step_counts=[128,128,160]))
    print("LOCKED",digest(R/"lock.json"),len(scripts),len(cfg["models"]),flush=True)


def sealed(full=False):
    z=read(R/"lock.json")
    assert z["strategy"]==digest(R/"strategy.json") and z["parent"]==PARENT
    assert z["prepared"]==digest(R/"prepared.json")
    for k,h in z["programs"].items():
        assert digest(W/k)==h,k
    if full:
        parent(True)
        for k,h in z["weights"].items():
            assert digest(S/"models"/k)==h
    return z


def panel():
    z=sealed(True)
    assert z["at"]<success("new",14)["registered"]
    two=collect(False)
    allvol={}
    layouts={}
    for j,(g,i) in enumerate(VOLUMES):
        q=read(R/f"new/scene10_{j}.json")["result"]
        assert q["index"]==j and q["group"]==g and q["offset"]==i
        assert q["n"]==64 and q["contact"]==(0 if g=="miss" else 64)
        assert q["source"]==2026129700+{"main":3,"miss":4,"stress":5}[g]
        f=S/"data"/q["name"]
        assert digest(f)==q["sha"] and f.stat().st_size==q["size"] and f.name not in allvol
        layouts[g]=layouts.get(g,np.zeros(6,int))+np.array(q["layout"])
        allvol[f.name]=q["sha"]
    assert layouts["main"].tolist()==[64]*4+[0,0] and layouts["stress"].tolist()==[0]*4+[64,64]
    persist("panel",dict(**two,volumes=allvol,layouts={k:v.tolist() for k,v in layouts.items()},
                         lock=digest(R/"lock.json"),unique=896))
    print("PANEL",digest(R/"panel.json"),two["modes"],len(allvol),flush=True)


def volume_data(batch):
    sealed()
    z=read(R/"panel.json")
    assert z["lock"]==digest(R/"lock.json")
    group,start=VOLUMES[batch]
    f=S/f"data/volume_{group}_{start:04d}.pt"
    assert digest(f)==z["volumes"][f.name]
    d=C.pack(f)
    return ({k:x.cuda() for k,x in d["initial"].items()},
            {k:x.cuda() for k,x in d["reference"].items()},
            {k:x.cuda() for k,x in d["fine"].items()},group)


if __name__=="__main__":
    assert __debug__
    {"lock":lock,"panel":panel,"check":sealed}[sys.argv[1]]()
