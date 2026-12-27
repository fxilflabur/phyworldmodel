"""Pinned ancestors, GPU baseline of the unmodified deployment paths."""
import os
from pathlib import Path
import torch
import numpy as np
from gate32 import W,S,R,read,digest
from origin17 import C,check,SEEDS,solid,strict,timed,build,prior2,prior_view,packets,Mesh3,Rig
from twins17 import parent,network,DVR,specimen,images
from shared17 import components
from trainr17 import make as old_gate,filename as old_name
from fork17 import unique
from trust17 import Adaptive
from inverse16 import forecast16
from outcome17 import call17
from metrics17 import force17

RVJ,SVJ,PREK=[Path(os.environ[k]) for k in ("RVJ","SVJ","PREK")]
LOCK="9135b80b9fb79a205abd8f061a069ba79c5dafff52e93ce8a22aebc2c2fa48f4"
FIELD="e3c39c575fa8527e48e970d8a21b93937c6a523b6f60d9b4a12fb7474d6b462f"
PACKAGE="315a9d9198abc382e0667c4d1440a92e36a0405950de2209335c7792a5af8e1d"


def ancestors(full=False):
    check(full)
    parent()
    assert digest(DVR/"records/lock.json")==FIELD
    assert digest(RVJ/"records/lock.json")==LOCK
    lock=read(RVJ/"records/lock.json")
    assert lock["parent"]==FIELD and lock["strategy"]==digest(RVJ/"records/strategy.json")
    for name,h in lock["programs"].items():
        assert digest(RVJ/name)==h
    artifact=read(PREK/"records/package.json")
    assert artifact["sha"]==PACKAGE
    if full:
        assert digest(Path(os.environ["ARCH"])/artifact["name"])==PACKAGE
        for name,h in lock["weights"].items():
            assert digest(SVJ/"models"/name)==h
    return lock["policy"]


def previous(stage,seed):
    mode="trust" if stage==15 else "aug"
    f=SVJ/"models"/old_name(stage,seed,mode)
    assert digest(f)==read(RVJ/"records/lock.json")["weights"][f.name]
    net=old_gate(stage,seed,mode)
    net.load_state_dict(C.pack(f),strict=True)
    return net.eval().requires_grad_(False)


def baseline_model(part,seed):
    if part=="P":
        m,base,methods=build(seed)
        return m,base,methods["HR"],dict(kv=network(17,seed,"kv"))
    a,_=components(seed)
    if part=="A":
        a.update(old=previous(15,seed),local=network(15,seed,"node"))
    return a


def collapse(rows):
    n=sum(r["n"] for r in rows[1:])
    t=sum(r["seconds"] for r in rows[1:])
    prep=sum(r["preparation_s"] for r in rows[1:])
    return dict(n=n,compute=t,prep=prep,rate=n/t,overall=n/(t+prep),peak=max(r["peak"] for r in rows[1:]))


@torch.no_grad()
def baseline(part,seed):
    assert not (R/"lock.json").exists() and seed==101
    strict()
    begin=C.now()
    opt=ancestors(part=="A")
    model=baseline_model(part,seed)
    logs=[]
    setup=C.now()-begin
    for j in range(4):
        t=C.now()
        if part=="P":
            d=prior2("dev" if not j else "fit",max(0,j-1)*64)
            view,seq=prior_view(d),packets(model[0],d,True)
            call=lambda:call17(model,view,seq,"kv",opt)
        else:
            i=(j+dict(A=0,B=4,V=8)[part])*32
            d=specimen(model["m"],"fit",i,impact=part=="A")
            frames,shots=images(model["rig"],d,"fit",i)
            p=d["prior"]
            def readout():
                return unique(model,p,frames,opt)[1]
            g,r,net=model["geom"],model["rig"],model["net"]
            if part=="A":
                estimate=readout()
                def call():
                    w=Adaptive(g,r,net,p,estimate,model["local"],model["old"],opt["15"])
                    for packet in shots["flex"]:
                        w.frame(packet)
                    return w.finish()
            elif part=="B":
                call=lambda:forecast16(g,net,p,readout())
            else:
                estimate=readout()
                call=lambda:forecast16(g,net,p,estimate)
        prep=C.now()-t
        y,cost=timed(call,64)
        assert y["finite"] and not y["violations"].any()
        logs.append(dict(**cost,warmup=j==0,preparation_s=prep,residual=float(y["residual"].max())))
        del y
    stats=collapse(logs)
    print("BASE",part,stats,flush=True)
    return dict(part=part,source="non-test",profile=stats,rows=logs,setup=setup,work_units=256,elapsed=C.now()-begin)
