"""Secondary panel. Never access a prior test input or change a trained weight."""
import os
from pathlib import Path
from statistics import mean
import numpy as np
import torch
import core32 as C
from gate32 import W,S,R,read,digest,persist,success
from world4 import strict
from trial7d import build
from observer7 import prior_view
from pilot7 import packets,elapsed
from state8 import rollout
from confidence8 import evaluate,COLUMNS,cost
from revision8 import advance

WX,SW=[Path(os.environ[k]) for k in ("WX","SXW")]
PARENT="a09e50f99b8c5aaa0a388bdd5910501f276b65197c50fc408786ac259315b22d"
GRID=tuple((b,k) for k in (.12,.24) for b in (.50,1.,2.,3.))


def check_parent(full=False):
    f=WX/"records/lock.json"
    assert digest(f)==PARENT
    q=read(f)
    for k,h in q["programs"].items():
        assert digest(WX/k)==h,k
    if full:
        for k,h in q["weights"].items():
            assert digest(SW/"models"/k)==h
    assert digest(WX/"records/strategy.json")==q["strategy"]
    return q


def original_setting():
    return tuple(read(WX/"records/strategy.json")["confidence"]["values"])


def existing(group):
    assert group in ("cal","dev")
    z=read(WX/"records/prepared.json")
    chunks=[]
    for i in range(0,64,16):
        f=SW/f"work/{group}_{i:04d}.pt"
        assert digest(f)==z["files"][f.name]["sha"]
        chunks.append(C.pack(f))
    return {k:torch.cat([q[k] for q in chunks]).cuda() for k in chunks[0]}


def stats(z,d):
    v=evaluate(z,d)
    out=cost(v)
    for k in ("drag48","retracted","retract_correct"):
        out[k]=float(v[:,COLUMNS.index(k)].mean())
    return out


@torch.no_grad()
def pilot(seed):
    strict()
    check_parent(True)
    m,base,paths=build(seed)
    d=existing("dev")
    x=prior_view(d)
    stream=packets(m,d,True)
    u=advance(m,base,paths["HR"],x,stream[:1],GRID[1],True,stop=37)
    del u
    trials=[]
    for b in (True,False):
        y,t=elapsed(lambda:advance(m,base,paths["HR"],x,stream,GRID[1],b))
        if b:
            for packet,(_,born,freed) in zip(stream,y["transitions"]):
                q=y["anchors"][packet.frame][0]
                assert not (freed&~((q<.15)|(packet.known&~packet.broken))).any()
        trials.append(dict(latch=b,metrics=stats(y,d),timing=t))
    return dict(source="dev",trials=trials,work_units=128,guard=True)


@torch.no_grad()
def tune(index):
    strict()
    assert not (R/"lock.json").exists()
    check_parent()
    d=existing("cal")
    x=prior_view(d)
    rows=[]
    for seed in (101,102):
        m,base,models=build(seed)
        for mode in ("X","XB"):
            series=packets(m,d,mode=="XB")
            if index==8:
                call=lambda:rollout(m,base,models["HR"],x,series,"HR",original_setting())
            else:
                call=lambda:advance(m,base,models["HR"],x,series,GRID[index])
            y,t=elapsed(call)
            rows.append(dict(seed=seed,mode=mode,timing=t,metrics=stats(y,d)))
            del y
    return dict(index=index,source="cal",rows=rows,work_units=256)


def select():
    success("pilot",1)
    success("tune",9)
    configs=[]
    for i in range(9):
        q=read(R/f"tune/tuneR_{i}.json")["result"]
        assert q["source"]=="cal" and q["index"]==i
        configs.append({k:{name:mean(t["metrics"][name] for t in q["rows"] if t["mode"]==k)
                            for name in q["rows"][0]["metrics"]} for k in ("X","XB")})
    scores=[]
    for i,c in enumerate(configs[:-1]):
        penalty=0
        values=[]
        for mode,x in c.items():
            b=configs[-1][mode]
            penalty+=sum((x["energy"]>=b["energy"],x["early"]>.80*b["early"],x["support"]>=b["support"],
                          x["end"]>b["end"]*1.02,x["velocity"]>b["velocity"]*1.02,x["f1"]<b["f1"]-.01))
            values.append(sum(w*x[k]/b[k] for w,k in zip((.30,.15,.20,.15,.20),
                              ("end","velocity","energy","support","drag48"))))
        scores.append((int(penalty),mean(values),i))
    best=min(scores)[2]
    persist("selected",dict(settings=GRID[best],choice=best,criteria=scores,groups=configs,grid=GRID,source="cal"))
    print("LOCKED CHOICE",scores,best,GRID[best],flush=True)


if __name__=="__main__":
    select()
