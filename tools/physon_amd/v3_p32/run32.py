"""Leak controls, calibration, detached release regressions and sealed forwards."""
from pathlib import Path
import time
import math
import numpy as np
import torch
import core32 as C
from engine32 import forecast,Mode,user_inputs,Ridge
from fit32 import restore
from heads32 import init_static,local_support,dynamic,hazard_input
from regions32 import program

SCALES=(.5,.75,1.,1.5,2.)
THRESHOLDS=(.25,.40,.55,.70,.85)
FIELDS=("x","v","first","axis","rate","ramp","A","damage")
QUOTA=C.E//5


def configure(strict=True,mixed=False):
    import regions32,engine32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(strict)
    regions32.MIXED=engine32.MIXED=mixed


def cohort(split,offset=0,n=64,fields=FIELDS):
    fs=list(C.shards(split))[offset//C.B:(offset+n)//C.B]
    pieces=[C.load_part(f,keep=fields) for f in fs]
    return {k:torch.cat([v[k] for v in pieces]) for k in fields}


def validate(res):
    assert bool(res["finite"]), "non-finite rollout"
    assert not bool(res["violations"].any()),res["violations"].tolist()
    limit=C.utc_job("audit","audit",42)["reference"]["limits"]
    if not all(v<=b for v,b in zip(res["residual"].tolist(),limit)):
        raise AssertionError(("balance",res["residual"].tolist(),limit))


def first_hit(d,origin):
    return torch.where(d["first"]>origin,d["first"],257).amin(1).long()


def checkpoints(d,origin):
    e=first_hit(d,origin)
    times=torch.stack([e-1,e,e+16,e+32,e+64,torch.full_like(e,256)],1)
    valid=(times>origin)&(times<=256)
    valid[:,0]&=e<=256
    return times.clamp(origin,256),valid,e


def pos_error(d,res,origin):
    t,good,e=checkpoints(d,origin)
    ii=torch.arange(len(e),device=t.device)[:,None]
    err=(res["x"][ii,t-origin]-d["x"][ii,t]).norm(dim=-1).mean(-1)
    return torch.stack(((err*good).sum(0),good.sum(0)),1).double()


def mechanism(m,models,d,arm):
    # A physically extreme threshold forces immediate eligible failures. The shadow's trajectory
    # must agree with the other shadow even though its event history is wholly different.
    p,u=user_inputs(d,C.EARLY)
    opts=dict(stop=C.EARLY+12,debug=True)
    forced=forecast(m,models,p,u,C.EARLY,Mode(False),threshold=1.e-11,**opts)
    never=forecast(m,models,p,u,C.EARLY,Mode(False),threshold=.999999,**opts)
    on=forecast(m,models,p,u,C.EARLY,Mode(True),threshold=1.e-11,**opts)
    other={k:v.clone() for k,v in d.items()}
    for k in ("x","v","damage"):
        other[k][:,C.EARLY+1:]=torch.nan
    other["first"]=torch.where(other["first"]>C.EARLY,100,other["first"])
    corrupted=forecast(m,models,*user_inputs(other,C.EARLY),C.EARLY,Mode(False),threshold=1.e-11,**opts)
    for res in (forced,never,on,corrupted):
        validate(res)
    keys=int((never["first"]!=forced["first"]).sum())
    assert keys>0
    assert int(on["debug"][1][1].sum())==0 and not on["debug"][1][0].any()
    gap=float((never["x"]-forced["x"]).abs().max())
    future=float((corrupted["x"]-forced["x"]).abs().max())
    lag=float((on["x"][:,:2]-forced["x"][:,:2]).abs().max())
    after=float((on["x"][:,2:]-forced["x"][:,2:]).abs().max())
    assert max(gap,future,lag)<1.e-5 and after>1.e-5,(gap,future,lag,after)
    assert all(torch.equal(l[1],r[1]) and torch.equal(l[3],r[3])
               for l,r in zip(forced["debug"],never["debug"]))
    active=forced["debug"][0][1]
    z=forced["debug"][0][2]
    eng,elas,ev,_=models
    ctrl=program(m,u)
    base,ini,st,v=init_static(m,ctrl,p,C.EARLY)
    x=p["x"][:,-1]
    dyn=dynamic(m,ctrl,x,v,C.EARLY,st,m.geometry(x)[1],local_support(m,active))
    extra=hazard_input(dyn,st,st)
    d_k=float((elas(m,z,base,dyn)-elas(m,torch.zeros_like(z),base,dyn)).abs().mean())
    d_h=float((ev(m,z,base,dyn,extra)-ev(m,torch.zeros_like(z),base,dyn,extra)).abs().mean())
    assert min(d_k,d_h)>0
    return dict(arm=arm,ledger_disagreements=keys,shadow_gap=gap,future_gap=future,same_first_step=lag,
                after_break_gap=after,inactive_second_force=0.,changed_k=d_k,changed_event=d_h)


@torch.no_grad()
def firewall(mesh,seed):
    configure()
    d=C.load_part(C.path_for("dev",0),keep=FIELDS)
    tiny={k:v[:2] for k,v in d.items()}
    out=[]
    for arm in C.STEMS:
        models=restore(arm,seed)
        out.append(mechanism(mesh,models,tiny,arm))
    return dict(assertions=out,status="PASS")


@torch.no_grad()
def rollout_bench(seed):
    # Same 16 dev origins each time. Vary parallelism only.
    m=C.Mesh()
    nets=restore("T",seed)
    d=C.load_part(C.path_for("dev",0),keep=FIELDS)
    rows=[]
    base=None
    for b in (4,8,16):
        warm=forecast(m,nets,*user_inputs({k:v[:b] for k,v in d.items()},C.EARLY),C.EARLY,Mode(True),stop=84)
        validate(warm)
        torch.cuda.reset_peak_memory_stats()
        intervals=[]
        xs=[]
        t0=C.now()
        for j in range(0,C.B,b):
            a,c=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            batch={k:v[j:j+b] for k,v in d.items()}
            a.record()
            r=forecast(m,nets,*user_inputs(batch,C.EARLY),C.EARLY,Mode(True))
            c.record()
            c.synchronize()
            intervals.append(a.elapsed_time(c))
            validate(r)
            xs.append(r["x"][:,-1].clone())
        dt=C.now()-t0
        x=torch.cat(xs)
        if base is None:
            base=x
        rows.append(dict(batch=b,examples=len(x),wall_s=dt,rate=len(x)/dt,cuda_ms=intervals,
                         max_delta=float((x-base).abs().max()),mean_delta=float((x-base).abs().mean()),
                         peak_mib=torch.cuda.max_memory_allocated()/2**20))
        print("ROLL_BENCH",rows[-1],flush=True)
    return dict(rows=rows,mode="actual-write",arm="T")


def evaluate_scales(d,res,origin):
    t=torch.tensor([4,8,16,24,32,45],device=res["x"].device)*4
    active=d["first"]>origin
    y=(d["first"][:,None,:]<=origin+t[None,:,None])
    mask=active[:,None,:]
    raw=res["cum"][:,t]
    ll=[]
    for s in SCALES:
        p=(-torch.expm1(-raw*s)).clamp(1.e-6,1-1.e-6)
        ll.append((torch.where(y,-p.log(),-torch.log1p(-p))*mask).double().sum())
    return torch.stack(ll),active.sum()*len(t)


def calibration(m,nets):
    # Both selection and scoring occur only on the explicit calibration split here.
    datasets=[C.load_part(f,keep=FIELDS) for f in C.shards("cal")]
    devloss=torch.zeros(len(SCALES),device=m.device,dtype=torch.float64)
    total=0
    reference=torch.zeros(6,2,dtype=torch.float64,device=m.device)
    for d in datasets:
        view=user_inputs(d,C.EARLY)
        res=forecast(m,nets,*view,C.EARLY,Mode(False))
        validate(res)
        xx,n=evaluate_scales(d,res,C.EARLY)
        devloss+=xx
        total+=n
        reference+=pos_error(d,res,C.EARLY)
    assert reference[[0,3,4,-1],1].min()>0
    scale=SCALES[int(devloss.argmin())]
    options=[]
    for p in THRESHOLDS:
        counts=torch.zeros_like(reference)
        for d in datasets:
            res=forecast(m,nets,*user_inputs(d,C.EARLY),C.EARLY,Mode(True),threshold=p,scale=scale)
            validate(res)
            counts+=pos_error(d,res,C.EARLY)
        assert torch.equal(counts[:,1],reference[:,1])
        ratio=(counts[:,0]/reference[:,0].clamp_min(1.e-12)).cpu().tolist()
        criterion=.45*ratio[3]+.45*ratio[4]+.1*ratio[5]+2*max(0.,ratio[0]-1.01)
        options.append(dict(threshold=p,criteria=criterion,ratios=ratio))
        print("cal",scale,p,round(criterion,6),[round(x,4) for x in ratio],flush=True)
    selected=min(options,key=lambda t:t["criteria"])
    return dict(scale=scale,threshold=selected["threshold"],options=options,
                count=reference[:,1].long().tolist(),scales=SCALES,losses=(devloss/total).cpu().tolist())


def release(m,nets,settings):
    solutions={}
    for commit,key in ((False,"record"),(True,"write")):
        gram=torch.zeros(4,4,dtype=torch.float64,device=m.device)
        rhs=torch.zeros(4,dtype=torch.float64,device=m.device)
        n=0
        for file in C.shards("release"):
            d=C.load_part(file,keep=FIELDS+("internal",))
            sink=Ridge(m,d["internal"])
            y=forecast(m,nets,*user_inputs(d,C.EARLY),C.EARLY,Mode(commit),**settings,collector=sink)
            validate(y)
            gram+=sink.gram
            rhs+=sink.rhs
            n+=sink.count
        sink.gram,sink.rhs=gram,rhs
        solutions[key]=dict(beta=sink.solution().tolist(),count=n,gram=gram.tolist(),rhs=rhs.tolist())
        print("release",key,solutions[key]["beta"],flush=True)
    return solutions


def oracle_dev(m,nets,settings,sol):
    # Do not use this diagnostic for any selection. No access in the test procedure.
    accum={}
    for k,flag in (("record",False),("write",True),("known_graph",True)):
        counts=torch.zeros(6,2,device=m.device,dtype=torch.float64)
        for f in C.shards("dev"):
            d=C.load_part(f,keep=FIELDS)
            rec=forecast(m,nets,*user_inputs(d,C.EARLY),C.EARLY,Mode(flag),**settings,
                         beta=sol["write"]["beta"],oracle_steps=d["first"] if k=="known_graph" else None)
            validate(rec)
            counts+=pos_error(d,rec,C.EARLY)
        accum[k]=(counts[:,0]/counts[:,1].clamp_min(1)).cpu().tolist()
    return accum


@torch.no_grad()
def tune(arm,seed):
    assert C.utc_job("invariant-strict","invariant",42)["status"]=="PASS"
    tick=C.now()
    m=C.Mesh()
    nets=restore(arm,seed)
    t0=C.now()
    cal=calibration(m,nets)
    settings={k:cal[k] for k in ("scale","threshold")}
    t1=C.now()
    sol=release(m,nets,settings)
    t2=C.now()
    oracle=oracle_dev(m,nets,settings,sol)
    t3=C.now()
    final=dict(arm=arm,seed=seed,calibration=cal,release=sol,oracle_dev=oracle,settings=settings,
               fit_hash=C.digest(C.S/f"models/{arm}_{seed}.pt"),cal_s=t1-t0,release_s=t2-t1,
               diagnostic_s=t3-t2,elapsed_s=t3-tick)
    saved=C.S/f"models/{arm}_{seed}.json"
    assert not saved.exists()
    C.save_json(saved,final)
    return dict(**final,final_hash=C.digest(saved))


def execute(name,seed):
    configure()
    if name=="speed":
        from profile32 import sweep
        return sweep(seed)
    if name.startswith("tune"):
        return tune(name[-1],seed)
    from score32 import evaluate
    return evaluate(name,seed)
