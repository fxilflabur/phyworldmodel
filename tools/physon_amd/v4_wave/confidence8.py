"""Calibrate without using the confirmation panel. Evaluate hard and effective topology separately."""
import numpy as np
import torch
from statistics import mean
from gate32 import R,S,W,digest,read,persist,success
from world4 import strict
import core32 as C
from trial7d import build,route
from observer7 import prior_view
from pilot7 import elapsed,packets,same
from metrics7 import COLS,score
from state8 import ConfidenceWorld,rollout,GRID,WORK
from paper import load

EXTRA=("lost48","leak48","drag48","wrong48","lost255","leak255","drag255","wrong255",
       "retract_correct","retract_wrong","suspect_true","suspect_false","final_pending")
COLUMNS=COLS+EXTRA+WORK


def evaluate(y,d):
    future=d["first"]
    metrics=score(y,d)
    extras=[]
    for step,when in ((192,192),(255,255)):
        loss,mag,active=y["support"][step]
        alive=future>when
        failed=(future<=when)&(future>128)
        # Broken in the reference, but still capable of exerting a force in this prediction.
        extras.extend(((loss*alive).sum(1),((1.-loss)*failed).sum(1),(mag*failed).sum(1),(active&failed).sum(1)))
    tp,fp,t,f=[metrics.new_zeros(len(metrics)) for _ in range(4)]
    for frame,born,retracted in y["transitions"]:
        alive=future>4*frame
        tp+=(retracted&alive).sum(1)
        fp+=(retracted&~alive).sum(1)
        t+=(born&~alive).sum(1)
        f+=(born&alive).sum(1)
    final_pending=((y["anchors"][48][1])&(y["first"]>256)).sum(1)
    extras.extend((tp,fp,t,f,final_pending))
    assert torch.equal(tp+fp,y["work"][:,WORK.index("retracted")])
    z=torch.cat((metrics,torch.stack(extras,1).double(),y["work"]),1)
    assert z.size(1)==len(COLUMNS) and z.isfinite().all()
    return z.cpu().numpy()


def cost(x):
    def val(k):
        return float(x[:,COLUMNS.index(k)].mean())
    f=2.*val("tp")/max(1.,2.*val("tp")+val("fp")+val("fn"))
    return dict(end=val("pos"),velocity=val("vel"),energy=val("kin_abs"),early=val("early_survivor"),
                support=val("lost48"),leak=val("leak48"),f1=f,
                objective=.32*val("pos")/.014+.16*val("vel")/.014+.25*val("kin_abs")/.00015+
                .14*(1.-f)+.06*val("lost48")/180.+.07*val("leak48")/600.)


@torch.no_grad()
def pilot(seed):
    strict()
    m,base,methods=build(seed)
    t=C.now()
    d=load("dev")
    view=prior_view(d)
    pkt=packets(m,d,True)
    ready=C.now()
    w=rollout(m,base,methods["HR"],view,pkt[:1],"ENERGY",stop=37)
    del w
    warm=C.now()
    out=[]
    for kind in ("HR","HOLD","REVISE","ENERGY"):
        y,perf=elapsed(lambda:rollout(m,base,methods["HR"],view,pkt,kind))
        if kind=="HR":
            baseline=route(m,base,methods["HR"],view,pkt)
            for k in ("x","v","first","cum","cause","residual","violations"):
                assert torch.equal(y[k],baseline[k]),k
            del baseline
        x=evaluate(y,d)
        out.append(dict(path=kind,timing=perf,metrics=cost(x),max_closure=float(abs(x[:,-1]).max()),
                        count=int(x[:,COLUMNS.index("retracted")].sum())))
        print(kind,out[-1]["metrics"],perf["seconds"],flush=True)
        del y
    return dict(status="PASS",baseline=True,load_s=ready-t,warm_s=warm-ready,items=out,work_units=256)


@torch.no_grad()
def calibrate(index):
    strict()
    assert not (R/"lock.json").exists()
    d=load("cal")
    view=prior_view(d)
    items=[]
    t=C.now()
    for seed in (101,102):
        m,base,methods=build(seed)
        for mode in ("X","XB"):
            series=packets(m,d,mode=="XB")
            y,perf=elapsed(lambda:rollout(m,base,methods["HR"],view,series,"ENERGY",GRID[index]))
            items.append(dict(seed=seed,mode=mode,values=cost(evaluate(y,d)),timing=perf))
            del y
    value=mean(x["values"]["objective"] for x in items)
    print("CAL",index,value,flush=True)
    return dict(split="cal",index=index,settings=GRID[index],rows=items,criterion=value,seconds=C.now()-t,work_units=256)


def settings():
    return tuple(read(R/"strategy.json")["confidence"]["values"])
