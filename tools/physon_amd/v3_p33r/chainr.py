"""Independent re-initialization from the AP encoder through the sparse local head.

The earlier fit/load helpers expect the original five frozen seeds. Reuse the
objectives, model classes, optimizers, causal encoders and validation rules,
while keeping all newly generated weights under the replication root.
"""
import gc
import os
import math
import time
import numpy as np
import torch
import core32 as C
import coarse
import fit31
import model31
from fit32 import objective,batches,evaluate
from training import Step
from trainz import train_mode,fit as fit_spatial
from spatial import Spatial,attach
from featuresz import data_for
from heads32 import Elastic,Hazard
from engine32 import Mode,forecast,user_inputs,Ridge
from run32 import configure,evaluate_scales,pos_error,SCALES,THRESHOLDS
from rollx import verified
from inputs_r import check_programs,FRESH,source


def save(name,seed,state):
    f=C.S/f"models/{name}_{seed}.pt"
    C.store(f,state)
    return C.digest(f)


def memory_reset():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def train_ap(fit,dev,seed):
    assert coarse.BATCH==608 and coarse.EPOCHS==48 and coarse.COUNT==26144
    start=C.now()
    torch.manual_seed(seed)
    model=coarse.model()
    gen=torch.Generator(device="cuda").manual_seed(seed*100+73)
    step=Step(model,coarse.objective_for(fit,"AP"),(torch.arange(608,device="cuda"),),coarse.LR,graph=True)
    best=float("inf")
    scores=[]
    losses=[]
    train_s=0.
    for ep in range(48):
        model.train()
        tic=C.now()
        order=torch.randperm(coarse.COUNT,generator=gen,device="cuda")
        vals=torch.empty(43,device="cuda")
        for j,ix in enumerate(order.split(608)):
            vals[j]=step((ix,),(ep+j/43)/48)
        train_s+=C.now()-tic
        losses.append(float(vals.mean()))
        assert np.isfinite(losses[-1])
        if (ep+1)%4==0:
            # Validation slice 716:793 is already packed into dev, so local indices start at zero.
            metrics=coarse.forecast(model,dev,0,len(dev["res"]),True)["main"]
            score=float(metrics[:,:,2:,0].mean())
            assert np.isfinite(score)
            scores.append([ep+1,score])
            if score<best:
                best=score
                chosen=ep+1
                snapshot=C.cpu_state(model)
    digest=save("AP",seed,snapshot)
    report=dict(stage="AP",epochs=48,updates=43*48,batch=608,windows=48*coarse.COUNT,chosen=chosen,
                best=best,scores=scores,loss=losses,train_s=train_s,wall_s=C.now()-start,weights=digest,
                peak=torch.cuda.max_memory_allocated()/2**20)
    print("AP",seed,chosen,round(report["wall_s"],2),flush=True)
    return snapshot,report


def train_d(fit,dev,seed,ap,cfg,epochs=48):
    start=C.now()
    assert fit31.BATCH==608 and fit31.EPOCHS==48 and cfg["micro"]==608 and cfg["graph"]
    torch.manual_seed(seed)
    model=model31.TemporalAP("D")
    model.base.load_state_dict(ap)
    model=model.to(device="cuda",memory_format=torch.channels_last)
    step=fit31.Stepper(model,model31.objective(fit),608,True)
    gen=torch.Generator(device="cuda").manual_seed(100*seed+73)
    best=float("inf")
    scores=[]
    loss=[]
    train_s=0.
    count=len(fit["res"])*30
    assert count==18240
    for ep in range(epochs):
        tic=C.now()
        model.train()
        ids=torch.randperm(count,device="cuda",generator=gen)
        stats=torch.empty((30,2),device="cuda")
        for j,b in enumerate(ids.split(608)):
            a,g=step(b,(ep*30+j)/(epochs*30))
            stats[j,0]=a
            stats[j,1]=g
        train_s+=C.now()-tic
        assert torch.isfinite(stats).all()
        loss.append(float(stats[:,0].mean()))
        if (ep+1)%4==0:
            metric=fit31.validation(model,dev)[-1]
            assert np.isfinite(metric)
            scores.append([ep+1,metric])
            if metric<best:
                best=metric
                chosen=ep+1
                snapshot=C.cpu_state(model)
            if (ep+1)%12==0:
                print("D",seed,ep+1,round(metric,7),round(train_s,2),flush=True)
    digest=save("D",seed,snapshot)
    return snapshot,dict(stage="D",batch=608,windows=count*epochs,epochs=epochs,updates=30*epochs,
                         train_s=train_s,wall_s=C.now()-start,weights=digest,chosen=chosen,best=best,
                         scores=scores,loss=loss,peak=torch.cuda.max_memory_allocated()/2**20)


def fine(m,seed,dynamic_state):
    backbone=model31.TemporalAP("D")
    backbone.load_state_dict(dynamic_state)
    backbone=backbone.requires_grad_(False).eval().cuda()
    train,fit_info=data_for(m,backbone,"fit")
    dev,dev_info=data_for(m,backbone,"dev")
    assert fit_info["n"]==4096 and dev_info["n"]==512
    models=[]
    reports=[]
    for stage,(name,ctor,ne) in enumerate([("elastic",Elastic,12),("event",Hazard,16)]):
        torch.manual_seed(seed+1000*(stage+1))
        g=torch.Generator(device="cuda").manual_seed(7100*seed+stage)
        created=C.now()
        head=ctor().cuda()
        loss=objective(m,train,stage)
        valid=objective(m,dev,stage)
        step=Step(head,loss,(torch.arange(32,device="cuda"),),.002,graph=True)
        best=float("inf")
        train_s=0.
        scores=[]
        for ep in range(ne):
            tic=C.now()
            head.train()
            ix=batches(4096,g)
            vals=torch.empty(128,device="cuda")
            for j,b in enumerate(ix):
                vals[j]=step(b,(ep+j/128)/ne)
            train_s+=C.now()-tic
            metric=evaluate(head,valid,512)
            avg=float(vals.mean())
            assert np.isfinite(avg+metric)
            scores.append([ep+1,metric,avg])
            if metric<best:
                best=metric
                chosen=ep+1
                snapshot=C.cpu_state(head)
        del step
        head.load_state_dict(snapshot)
        models.append(head.eval().requires_grad_(False))
        reports.append(dict(stage=name,batch=32,epochs=ne,windows=4096*ne,updates=128*ne,train_s=train_s,
                            wall_s=C.now()-created,scores=scores,chosen=chosen,best=best,
                            peak=torch.cuda.max_memory_allocated()/2**20))
    metrics,spatial=fit_spatial(m,train,dev,models[1],"A3",seed,True)
    refiner=Spatial("A3")
    refiner.load_state_dict(spatial)
    models.append(refiner.requires_grad_(False).eval().cuda())
    reports.append(dict(stage="A3",**metrics,peak=torch.cuda.max_memory_allocated()/2**20))
    weights=save("heads",seed,dict(elastic=C.cpu_state(models[0]),event=C.cpu_state(models[1]),A3=spatial))
    return (backbone,*models),dict(cache=[fit_info,dev_info],stages=reports,weights=weights)


@torch.no_grad()
def calibrate(m,nets):
    from dynamicsb import run
    from advance import hybrid
    d=source("cal")
    at=C.EARLY
    view=user_inputs(d,at)
    baseline=verified(forecast(m,nets,*view,at,Mode(False)))
    likelihood,total=evaluate_scales(d,baseline,at)
    scale=SCALES[int(likelihood.argmin())]
    ref=pos_error(d,baseline,at)
    del baseline
    options=[]
    for cut in THRESHOLDS:
        y=verified(forecast(m,nets,*view,at,Mode(True),scale=scale,threshold=cut))
        err=pos_error(d,y,at)
        assert torch.equal(err[:,1],ref[:,1])
        ratio=(err[:,0]/ref[:,0].clamp_min(1.e-12)).tolist()
        cost=.45*ratio[3]+.45*ratio[4]+.10*ratio[5]+2*max(0.,ratio[0]-1.01)
        options.append(dict(cut=cut,ratio=ratio,cost=cost))
        del y
    policy=dict(scale=scale,threshold=min(options,key=lambda v:v["cost"])["cut"])
    del d,view
    r=source("release")
    sink=Ridge(m,r["internal"])
    roll=verified(forecast(m,nets,*user_inputs(r,at),at,Mode(True),**policy,collector=sink))
    assert sink.count==36864000
    beta=sink.solution().tolist()
    assert np.isfinite(beta).all()
    del roll,sink,r
    # Independent comparison against engine32 on non-test inputs. All methods
    # see the same B64 seed, initialized states and observed history.
    dev=source("dev")
    matched=[]
    for clock in (C.EARLY,C.LATE):
        inputs=user_inputs(dev,clock)
        ref=verified(forecast(m,nets,*inputs,clock,Mode(True),**policy,beta=beta))
        if clock==C.EARLY:
            mirror=run(m,nets,inputs,policy,beta,"A0")
        else:
            mirror=hybrid(m,nets,*inputs,clock,policy,beta,use_estimate=False)
        assert all(torch.equal(ref[k],mirror[k]) for k in ("x","v","first"))
        matched.append(clock)
        del ref,mirror
    return dict(settings=policy,release=beta,choices=options,scales=list(SCALES),nll=(likelihood/total).tolist(),
                matched=matched,dev_cases=64)


def train(seed):
    assert seed in FRESH
    assert not (C.RECORDS/"seal.json").exists()
    start=C.now()
    cfg=check_programs()
    assert seed in C.read_json(C.RECORDS/"sources.json")["seeds"]
    if seed!=101:
        assert C.utc_job("baseline","chain",101)["status"]=="PASS"
    train_mode()
    fit=model31.old_data("fit")
    dev=model31.old_data("dev")
    assert len(fit["res"])==608 and len(dev["res"])==77
    prepared=C.now()
    ap,ap_record=train_ap(fit,dev,seed)
    memory_reset()
    d,d_record=train_d(fit,dev,seed,ap,cfg)
    del fit,dev,ap
    memory_reset()
    m=attach(C.Mesh())
    nets,heads=fine(m,seed,d)
    memory_reset()
    configure()
    tc=C.now()
    selection=calibrate(m,nets)
    seconds=C.now()-tc
    path=C.S/f"models/settings_{seed}.json"
    assert not path.exists()
    C.save_json(path,selection)
    total=sum(z["windows"] for z in [ap_record,d_record,*heads["stages"]])
    return dict(status="PASS",seed=seed,work_units=total,ap=ap_record,temporal=d_record,heads=heads,
                calibration=selection,calibration_s=seconds,settings_sha=C.digest(path),ready_s=prepared-start,
                seconds=C.now()-start,calibration_peak=torch.cuda.max_memory_allocated()/2**20)
