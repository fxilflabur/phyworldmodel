"""Train a very small regional scheduler from same-state branches, calibrate separate heads."""
from pathlib import Path
import torch
import numpy as np
import core32 as C
from engine32 import user_inputs
from run32 import configure
from inspectx import timed
from loopz import simulate
from measurex import scene
from aggregatex import combine
from dynamicsb import World,Benefit,AT,WINDOW,FORKS,QUOTAS,run,branches,targets
from sourcesb import build,data

CUTS=(.25,.40,.55,.70,.85,.93,.97,.99,.995,.999)
EPOCHS=24
BATCH=8192


def parity(x,y):
    return all(torch.equal(x[k],y[k]) for k in ("x","v","first","cum"))


def compare_base(m,nets,alt,view,p,beta):
    logs={}
    first=None
    for kind,source,models in (("A0","A0",nets),("risk3026","A3",nets),("F0","F0",alt)):
        teacher,_=timed(lambda:simulate(m,models,*view,AT,p,beta,kind=source))
        fresh,perf=timed(lambda:run(m,models,view,p,beta,kind))
        assert parity(teacher,fresh),kind
        logs[kind]=dict(same=True,**perf)
        if kind=="A0":
            first={k:fresh[k][:,-1].clone() for k in ("x","v","cum")}
            first["first"]=fresh["first"].clone()
        del teacher,fresh
    return logs,first


@torch.no_grad()
def pilot(seed):
    configure()
    start=C.now()
    m,nets,alt,p,beta=build(seed)
    d=data("dev")
    view=user_inputs(d,AT)
    load_s=C.now()-start
    run(m,nets,view,p,beta,"risk3026",stop=84)
    logs,ref=compare_base(m,nets,alt,view,p,beta)
    tick=C.now()
    x,ab,state,balance=branches(m,nets,view,p,beta)
    fork_s=C.now()-tick
    assert all(torch.equal(ref[k],getattr(state,k)) for k in ref)
    delta=targets(m,ab,d["x"])
    assert x.shape[:3]==delta.shape==(64,11,100)
    assert torch.isfinite(x).all() and torch.isfinite(delta).all() and delta.abs().sum()>0.
    fake=Benefit(x.shape[-1]).to(m.device).eval().requires_grad_(False)
    paired={}
    for kind in ("risk64","risk256","risk756","gain256","reverse256","strain256","random256"):
        y,perf=timed(lambda:run(m,nets,view,p,beta,kind,router=fake,stop=108))
        assert int(y["reads"])==32*64*QUOTAS[kind]
        paired[kind]=dict(**perf,reads=int(y["reads"]),routes=y["routes"])
        del y
    return dict(status="PASS",n=64,source="dev",references=logs,paired=paired,fork_end_equal=True,
                fork_s=fork_s,load_s=load_s,windows=FORKS,features=x.shape[-1],count=delta.numel(),
                nonzero=int((delta!=0).sum()),mean_delta=float(delta.mean()),residual=balance.tolist(),
                elapsed_s=C.now()-start,work_units=64*6)


def labels(m,nets,p,beta,split):
    points=[]
    labels=[]
    timings=[]
    count=8 if split=="fit" else 1
    for i in range(count):
        t=C.now()
        d=data(split,i)
        view=user_inputs(d,AT)
        te=C.now()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        x,ab,state,peak=branches(m,nets,view,p,beta)
        b.record()
        tf=C.now()
        # Predictions and fork end-states are fixed. Only now touch reference positions for scoring.
        y=targets(m,ab,d["x"])
        assert x.shape[:3]==y.shape==(64,11,100)
        points.append(x.reshape(-1,x.size(3)))
        labels.append(y.reshape(-1))
        timings.append(dict(split=split,batch=i,scenes=64,windows=11,n=y.numel(),load_s=te-t,compute_s=tf-te,
                            gpu_ms=a.elapsed_time(b),score_s=C.now()-tf,residual=peak.tolist()))
        del state,ab,d,view
        print("BRANCH",split,i,round(tf-t,3),flush=True)
    X,Y=torch.cat(points),torch.cat(labels)
    assert torch.isfinite(X).all() and torch.isfinite(Y).all()
    return X,Y,timings


def correlation(a,b):
    x=a-a.mean()
    y=b-b.mean()
    return float((x*y).sum()/(x.norm()*y.norm()).clamp_min(1.e-12))


@torch.no_grad()
def inspect(model,x,y,baseline):
    pred=model(x)
    target=torch.asinh(y*1.e5)
    mse=float((pred-target).square().mean())
    assert np.isfinite(mse)
    ids=torch.argsort(pred.view(-1,100),dim=1)
    gain=y.view(-1,100).gather(1,ids)
    return dict(mse=mse,dumb=float((target-baseline).square().mean()),rho=correlation(pred,target),
                raw_rho=correlation(pred,y),abs_mean=float(y.abs().mean()),avg=float(y.mean()),
                upper=float(gain[:,-10:].mean()),lower=float(gain[:,:10].mean()),nonzero=int((y!=0).sum()))


def train(seed):
    configure()
    assert C.utc_job("base","baseB",42)["status"]=="PASS"
    start=C.now()
    m,main,_,p,beta=build(seed)
    x,y,t=labels(m,main,p,beta,"fit")
    dev,ref,dt=labels(m,main,p,beta,"dev")
    torch.manual_seed(2301+seed)
    g=torch.Generator(device=m.device).manual_seed(6220+seed)
    model=Benefit(x.size(1)).to(m.device)
    model.avg.copy_(x.mean(0))
    model.std.copy_(x.std(0).clamp_min(1.e-5))
    target=torch.asinh(y*1.e5)
    baseline=target.mean()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1.e-4,fused=True)
    best=float("inf")
    trace=[]
    time0=C.now()
    for e in range(EPOCHS):
        model.train()
        opt.param_groups[0]["lr"]=.002*(.1+.9*.5*(1+np.cos(np.pi*e/EPOCHS)))
        order=torch.randperm(len(x),device=m.device,generator=g)
        losses=[]
        for batch in order.split(BATCH):
            out=model(x[batch])
            loss=(out-target[batch]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            losses.append(loss.detach()*len(batch))
        val=inspect(model.eval(),dev,ref,baseline)
        metric=float(torch.stack(losses).sum()/len(x))
        assert np.isfinite(metric)
        trace.append(dict(epoch=e+1,loss=metric,dev=val["mse"],elapsed_s=C.now()-time0))
        if val["mse"]<best:
            best=val["mse"]
            chosen=e+1
            diagnostics=val
            snapshot=C.cpu_state(model)
    end=C.now()
    f=C.S/f"models/u_{seed}.pt"
    C.store(f,snapshot)
    return dict(seed=seed,weights=C.digest(f),parameters=sum(v.numel() for v in model.parameters()),features=x.shape[1],
                work_units=len(x)*EPOCHS,train_n=len(x),dev_n=len(dev),bs=BATCH,epochs=EPOCHS,curve=trace,choice=chosen,
                diagnostics=diagnostics,branches=t+dt,train_s=end-time0,elapsed_s=end-start)


def get_router(seed):
    f=C.S/f"models/u_{seed}.pt"
    record=C.utc_job("design","learn",seed)
    assert C.digest(f)==record["weights"]
    router=Benefit(record["features"])
    router.load_state_dict(C.pack(f))
    return router.cuda().eval().requires_grad_(False)


def score(m,d,y):
    q=scene(m,y,d)
    from measurex import truth
    good=truth(d)[1].cpu().numpy()
    mid=combine(q[good[:,2],2])
    end=combine(q[:,3])
    return dict(p16=mid["pos"],pos=end["pos"],vel=end["vel"],f1=end["f1"],fp=end["fp"],fn=end["fn"])


@torch.no_grad()
def calibrate(seed):
    configure()
    assert C.utc_job("base","baseB",42)["status"]=="PASS"
    t=C.now()
    m,main,alt,orig,beta=build(seed)
    d=data("cal")
    view=user_inputs(d,AT)
    grid={}
    for name,models in (("Acal",main),("Fcal",alt)):
        series=[]
        for cut in CUTS:
            policy=dict(scale=2.,threshold=cut)
            y,perf=timed(lambda:run(m,models,view,policy,beta,name))
            series.append(dict(cut=cut,**score(m,d,y),stats=perf))
            del y
        grid[name]=series
    base=next(q for q in grid["Acal"] if q["cut"]==orig["threshold"])
    best={}
    for name,rows in grid.items():
        for q in rows:
            penalty=max(0.,q["p16"]/base["p16"]-1.02)+max(0.,q["vel"]/base["vel"]-1.02)+max(0.,base["f1"]-.01-q["f1"])
            q.update(violation=penalty,feasible=penalty==0.)
        first=min(rows,key=lambda z:(z["violation"],z["pos"],z["cut"]))
        best[name]=dict(scale=2.,threshold=first["cut"],feasible=first["feasible"])
    return dict(seed=seed,n=64,source="cal",original=orig,selected=best,grid=grid,elapsed_s=C.now()-t,
                work_units=len(CUTS)*2*64)


@torch.no_grad()
def verify(seed):
    configure()
    m,main,_,orig,beta=build(seed)
    d=data("dev")
    view=user_inputs(d,AT)
    router=get_router(seed)
    args=(m,main,view,orig,beta)
    trace={}
    outputs={}
    for k in ("risk256","gain256","reverse256"):
        y,rec=timed(lambda:run(*args,k,router))
        assert y["routes"]==(0 if k=="risk256" else 11) and int(y["reads"])==64*180*256
        trace[k]=dict(**rec,routes=y["routes"],reads=int(y["reads"]))
        outputs[k]={z:y[z].clone() for z in ("x","v","first")}
        del y
    # Finite but incorrect future information must not affect predictions.
    d["x"][:,AT+1:]=1700.
    d["first"][d["first"]>AT]=AT+1
    d["damage"][:,AT+1:]=1.
    poisoned=user_inputs(d,AT)
    y=run(m,main,poisoned,orig,beta,"gain256",router)
    assert all(torch.equal(y[z],v) for z,v in outputs["gain256"].items())
    shifts={k:int((v["first"]!=outputs["gain256"]["first"]).sum()) for k,v in outputs.items()}
    assert shifts["risk256"] and shifts["reverse256"]
    return dict(status="PASS",future_blocked=True,source="dev",changes=shifts,work_units=256,trace=trace)
