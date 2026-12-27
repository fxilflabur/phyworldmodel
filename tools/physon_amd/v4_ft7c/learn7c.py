"""Material history screen. Frozen observation streams are shared by all four attention arms."""
import os
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
import core32 as C
from gate32 import R,S,W,digest,read,persist,success
from history7 import BRANCHES,Heads,token
from inputs7 import FRAMES,SEEDS
from separate7 import F7,K7,PRIOR,original,networks
from pilot7 import packets
from engine7 import predict
from observer7 import prior_view,BASE
from physics4 import prepare_mesh
from world4 import strict
from training import Step,benchmark
from train4 import precision

LR=.002
EPOCHS=10


def training_data(group,start):
    assert group in ("fit","dev")
    index=read(F7/"records/prepared.json")["files"]
    shards=[]
    for i in range(start,start+64,16):
        f=K7/f"work/{group}_{i:04d}.pt"
        assert digest(f)==index[f.name]["sha"]
        shards.append(C.pack(f))
    return {k:torch.cat([v[k] for v in shards],0).cuda() for k in shards[0]}


@torch.no_grad()
def tape(m,obs,d,y,half=False):
    assert len(y["trace"])==4
    raw=[]
    for a,x,v in y["trace"]:
        _,_,h=obs.motion(m,a)
        feature=token(obs,m,a,h)
        raw.append(feature.half() if half else feature)
    z={k:torch.stack([row[0][k] for row in y["trace"]],1) for k in ("touch","known")}
    # Truth is only used in the loss and fixed-tape evaluation.
    return dict(**z,raw=torch.stack(raw,1),first=d["first"],target=d["target"])


@torch.no_grad()
def build(m,prior,group,n):
    strict()
    base,obs,rule=prior
    store={}
    timings=[]
    for i in range(n//64):
        t=C.now()
        d=training_data(group,64*i)
        view=prior_view(d)
        t1=C.now()
        for j,links in enumerate((False,True)):
            seq=packets(m,d,links)
            y=predict(m,base,None,view,seq,"K",rule,stop=48,capture=True)
            raw=tape(m,obs,d,y,half=True)
            start=(j*n+64*i)
            for k,x in raw.items():
                if k not in store:
                    store[k]=x.new_empty(n*2,*x.shape[1:])
                store[k][start:start+64].copy_(x)
            del raw,y,seq,x
        timings.append(dict(read_s=t1-t,collect_s=C.now()-t1))
        del d,view
    return store,dict(bytes=sum(x.numel()*x.element_size() for x in store.values()),sequences=n*2,times=timings)


def reduce(x,mask):
    return (x*mask).sum()/mask.sum().clamp_min(1)


def losses(model,z):
    losses=[]
    true_k,true_c=z["target"].unbind(-1)
    for branch,head in model.heads.items():
        state=None
        vals=[]
        for j,frame in enumerate(FRAMES):
            touch=z["touch"][:,j]
            state,post,logit=head(branch,z["raw"][:,j],touch,state)
            k,c,sk,sc,_=post.unbind(-1)
            dead=z["first"]<=frame*4
            valid=touch&~dead
            unknown=touch&~z["known"][:,j]
            lk=.5*((true_k-k)/sk).square()+torch.log(sk/.32)
            lc=.5*((true_c-c)/sc).square()+torch.log(sc/.012)
            q=F.binary_cross_entropy_with_logits(logit,dead.float(),reduction="none")
            vals.append(.4*reduce(lk,valid)+.6*reduce(lc,valid)+1.5*reduce(q,unknown))
        losses.append(torch.stack(vals).mean())
    return torch.stack(losses)


def objective(data):
    def fn(model,ids):
        return losses(model,{k:v[ids] for k,v in data.items()}).sum()
    return fn


def new(seed):
    torch.manual_seed(74000+seed)
    return Heads().cuda()


def profile(seed):
    strict()
    ref=original(True)
    prior=networks("FT2",seed)
    m=prepare_mesh(C.Mesh())
    tr,cache=build(m,prior,"fit",64)
    model=new(seed)
    test={k:v[:2] for k,v in tr.items()}
    g=losses(model,test)
    g.sum().backward()
    stats={k:sum(float(p.grad.abs().sum()) for p in h.parameters() if p.grad is not None) for k,h in model.heads.items()}
    assert all(x>0 and np.isfinite(x) for x in stats.values())
    flags={}
    with torch.no_grad():
        x,mask=tr["raw"][:2,0],tr["touch"][:2,0]
        for branch,h in model.heads.items():
            old,curr,_=h(branch,x,mask)
            _,again,_=h(branch,x,mask,old)
            change=float((curr-again).abs().max())
            assert (change>0)==(branch in ("T","H"))
            flags[branch]=change
    del model,g
    precision()
    trfn=objective(tr)
    idx=torch.randperm(128,device=m.device,generator=torch.Generator(device=m.device).manual_seed(7315))
    trials=[]
    for b in (2,4,8):
        torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info()
        if trials and max(trials[-1][k]["peak_MiB"] for k in ("eager","graph"))*2+8*cache["bytes"]/2**20>min(.75*total,.87*(free+torch.cuda.memory_reserved()))/2**20:
            break
        out=benchmark(lambda:new(seed),trfn,[(x,) for x in idx.split(b)],LR,warm=32//b,reps=96//b)
        print("BATCH",b,out["selected"],out[out["selected"]]["rate"],out["graph"]["peak_MiB"],flush=True)
        trials.append(out)
    best=max(trials,key=lambda a:a[a["selected"]]["rate"])
    return dict(status="PASS",batch=best["eager"]["batch"],graph=best["selected"]=="graph",cache=cache,
                grads=stats,controlled=flags,trials=trials,work_units=len(trials)*192)

@torch.no_grad()
def fixed(model,z):
    """Per scene, one common K trajectory. All errors use the same true-live masks."""
    result={}
    true_k,true_c=z["target"].unbind(-1)
    for branch,head in model.heads.items():
        state=None
        keep=true_k.new_tensor(BASE)[None,None]
        rows=[]
        for j,frame in enumerate(FRAMES):
            touch=z["touch"][:,j]
            state,post,logit=head(branch,z["raw"][:,j],touch,state)
            keep=torch.where(touch[...,None],post,keep)
            k,c,sk,sc,q=keep.unbind(-1)
            alive=z["first"]>4*frame
            mask=touch&~z["known"][:,j]
            def avg(x,valid=alive):
                return (x*valid).double().sum(1)/valid.sum(1).clamp_min(1)
            ak=avg((true_k-k).abs())
            ac=avg((true_c-c).abs())
            br=avg((q-(~alive).float()).square(),mask)
            v=[.5*(ak/.26+ac/.0096),ak,ac,br,avg((true_k-k).abs()<=1.645*sk),
               avg((true_c-c).abs()<=1.645*sc),avg(sk),avg(sc),avg((true_k-2.).abs()),
               avg((true_c-.072).abs()),alive.sum(1),mask.sum(1)]
            rows.append(torch.stack(v,1))
        result[branch]=torch.stack(rows,1)
    return result


def getmodel(seed):
    if seed in (101,102):
        phase="screen"
    else:
        phase="expand"
    rec=read(R/f"{phase}/fitC_{seed}.json")["result"]
    path=S/f"models/Heads_{seed}.pt"
    assert digest(path)==rec["hash"]
    model=Heads()
    model.load_state_dict(C.pack(path))
    return model.eval().requires_grad_(False).cuda()


def fit(seed):
    assert seed in SEEDS and not (R/"lock.json").exists()
    if seed not in (101,102):
        assert read(R/"decision.json")["expand"]
    cfg=read(R/"pilot/profileC_101.json")["result"]
    assert cfg["status"]=="PASS"
    bs=cfg["batch"]
    prior=networks("FT2",seed)
    m=prepare_mesh(C.Mesh())
    start=C.now()
    tr,fit_log=build(m,prior,"fit",512)
    va,dev_log=build(m,prior,"dev",64)
    precision()
    model=new(seed)
    assert all(sum(v.numel() for v in h.parameters())==5157 for h in model.heads.values())
    fn=objective(tr)
    vf=objective(va)
    timer=C.now()
    step=Step(model,fn,(torch.arange(bs,device=m.device),),LR,graph=cfg["graph"])
    gen=torch.Generator(device=m.device).manual_seed(75000+seed)
    trace=[]
    best=float("inf")
    seconds=0.
    for ep in range(EPOCHS):
        model.train()
        tic=C.now()
        vals=torch.empty(1024//bs,device=m.device)
        for j,i in enumerate(torch.randperm(1024,device=m.device,generator=gen).split(bs)):
            vals[j]=step((i,),(ep+j*bs/1024)/EPOCHS)
        seconds+=C.now()-tic
        avg=float(vals.mean())
        model.eval()
        with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
            dev=float(torch.stack([vf(model,i) for i in torch.arange(128,device=m.device).split(bs)]).mean())
        assert np.isfinite(avg+dev)
        if dev<best:
            best=dev
            selected=ep+1
            state=C.cpu_state(model)
        trace.append(dict(epoch=ep+1,train=avg,dev=dev,compute=seconds))
        if ep in (0,4,9):
            print("EPOCH",seed,ep+1,avg,dev,flush=True)
    del step,tr
    out=S/f"models/Heads_{seed}.pt"
    C.store(out,state)
    model.load_state_dict(state)
    strict()
    # Re-render development features in full precision for the screen.
    checks=[]
    d=training_data("dev",0)
    view=prior_view(d)
    base,observer,rule=prior
    for flag in (False,True):
        series=packets(m,d,flag)
        y=predict(m,base,None,view,series,"K",rule,stop=48,capture=True)
        hold=tape(m,observer,d,y)
        errors=fixed(model,hold)
        checks.append({k:x[:,-1].mean(0).tolist() for k,x in errors.items()})
    return dict(seed=seed,hash=digest(out),parent=digest(K7/f"models/FT2_{seed}.pt"),batch=bs,graph=cfg["graph"],
                checks=checks,fit=fit_log,dev=dev_log,trace=trace,chosen=selected,best=best,rate=10240/seconds,
                load_s=timer-start,seconds=C.now()-start,work_units=10240)


def decide():
    success("screen",2)
    values=[]
    for s in (101,102):
        q=read(R/f"screen/fitC_{s}.json")["result"]
        assert digest(S/f"models/Heads_{s}.pt")==q["hash"]
        values+=q["checks"]
    avg={k:np.mean([z[k] for z in values],0).tolist() for k in BRANCHES}
    err=avg["H"][0]/avg["L"][0]-1
    brier=avg["H"][3]/avg["G"][3]-1
    expand=err<=-.003 or brier<=-.01
    persist("decision",dict(metric=err,brier=brier,expand=expand,dev=avg,source="dev",seeds=[101,102],
                            code=digest(Path(__file__))))
    print("DECISION",err,brier,expand,flush=True)


if __name__=="__main__":
    decide()
