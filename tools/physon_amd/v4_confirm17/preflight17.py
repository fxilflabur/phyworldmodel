"""Calibrate on non-test families, then exercise the actual streaming path."""
import torch
import numpy as np
from gate32 import R,S,read,persist,digest,success
from policy17 import DEVSEEDS,TEMP,THRESHOLD,choose16
from origin17 import C,SEEDS,strict,check,build,packets,prior_view,motion
from shared17 import receipt,components
from trainr17 import load,PATHS
from twins17 import network,specimen,images,SEAL,parent
from trust17 import prefix,rms,Adaptive
from fork17 import unique,stop,resume
from inverse16 import decode,forecast16,candidate
from select17 import sheet
from outcome17 import call17

GRID=(.004,.006,.008,.009,.010,.011,.012,.013,.014,.015,.016,.018,.020,.022,.025)
RECHECK=(2.,.71,1.,0.)


@torch.no_grad()
def calibrate(i):
    strict()
    assert i in (0,1) and not (R/"lock.json").exists()
    rows=[]
    for seed in DEVSEEDS:
        model,opt=components(seed)
        m,g,rig=model["m"],model["geom"],model["rig"]
        d=specimen(m,"cal",i*32)
        frames,shots=images(rig,d,"cal",i*32)
        x,est=unique(model,d["prior"],frames,opt)
        quiet,flex=prefix(g,rig,model["net"],d["prior"],est,shots)
        a,b=rms(quiet),rms(flex)
        costs=[float((a>=t).float().mean()+(b<t).float().mean()) for t in GRID]
        gate=load(15,seed)
        q=float((gate(quiet)>=0).float().mean())
        f=float((gate(flex)>=0).float().mean())
        mu,sd,logit=load(16,seed)(x)
        scores=[]
        f1=[]
        truth=d["gap"]
        for t in TEMP:
            p=(logit/t).sigmoid()
            scores.append(float((p-truth.float()).square().mean()))
            f1.append([float((2.*((p>=k)&truth).sum())/((p>=k).sum()+truth.sum()).clamp_min(1)) for k in THRESHOLD])
        rows.append(dict(seed=seed,mse=float((mu-d["field"]).square().mean()),brier=scores,f1=f1,rms=costs,
                         quiet=q,flex=f))
    return dict(source="cal",rows=rows,work_units=128)


def choose():
    check(True)
    old=parent()
    for k,n in (("init",1),("cache",65),("pilot",2),("fit",16),("tune",2)):
        success(k,n)
    assert not (R/"lock.json").exists()
    weights={}
    features={}
    for stage in PATHS:
        for seed in SEEDS:
            a=read(R/f"fit/fit{stage}_{seed}.json")["result"]
            z=a["models"][PATHS[stage][0]]
            assert z["best"]==min(t[1] for t in z["loss"])==z["loss"][z["choice"]-1][1]
            assert digest(S/"models"/z["name"])==z["sha"]
            weights[z["name"]]=z["sha"]
    v=[]
    for j in range(66):
        a=receipt(j)
        path=S/"work"/a["name"]
        assert a["source"]==("dev" if j<2 else "fit") and a["sha"]==digest(path)
        features[path.name]=a["sha"]
        if j>=2:
            z=C.pack(path)
            v.append((z["field"],z["gap"]))
    field=torch.cat([z[0] for z in v]).double()
    prior=dict(mean=field.mean(0).float().tolist(),sd=field.std(0).float().tolist(),
               missing=torch.cat([z[1] for z in v]).double().mean(0).float().tolist())
    rows=[read(R/f"tune/tune16_{j}.json")["result"] for j in (0,1)]
    assert all(a["source"]=="cal" for a in rows)
    opt,cal=choose16(rows)
    costs=np.mean([q["rms"] for z in rows for q in z["rows"]],0)
    policy=dict(rms=GRID[int(costs.argmin())],prob=.5,enhanced=opt,coarse=old["policy"]["17"])
    policy.update({"15":old["policy"]["15"]["local"],"16":old["policy"]["16"],"17":RECHECK})
    persist("strategy",dict(prior=prior,weights=weights,features=features,policy=policy,cal=cal,
              rms_grid=GRID,rms_costs=costs.tolist(),parent=SEAL))
    print("POLICY",policy,digest(R/"strategy.json"),flush=True)


def models(stage,seed,locked):
    if stage==17:
        m,base,methods=build(seed)
        return m,base,methods["HR"],{"kv":network(17,seed,"kv")}
    a,_=components(seed)
    p=read(R/"strategy.json")["prior"]
    a.update(body=motion(seed),local=network(15,seed,"node"),trust=load(15,seed,seal=locked),
             enhanced=load(16,seed,seal=locked),
             train_prior={k:torch.tensor(v,dtype=torch.float32,device="cuda") for k,v in p.items()})
    return a


def adaptive(a,public,est,frames,opt,mode="trust"):
    w=Adaptive(a["geom"],a["rig"],a["net"],public,est,a["local"],a["trust"],opt["15"],mode,opt["rms"])
    for pkt in frames:
        w.frame(pkt)
    return w.finish()


def check17(model,opt):
    d=sheet("dev")
    view=prior_view(d)
    seq=packets(model[0],d,True)
    start=stop(model,view,seq)
    for k in ("LATCH","coarse","kv"):
        slow=call17(model,view,seq,k,opt)
        fast=resume(model,start,k,opt)
        for j in ("x","v","first","post_force","post_loss","residual","violations"):
            assert torch.equal(slow[j],fast[j])
        assert start.frame==48 and not start.record and not start.snapshots and not start.updates
        del slow,fast
    return dict(native=True,equal=True,branches=3)


def check3(model,d,frames,opt):
    probes,shots=frames
    p=d["prior"]
    x,est=unique(model,p,probes,opt)
    b=model["train_prior"]
    q=decode(model["enhanced"],torch.zeros_like(x),b,opt["enhanced"])
    for k,t in (("material","mean"),("sd","sd"),("prob","missing")):
        assert torch.equal(q[k],b[t].expand_as(q[k]))
    quiet,flex=prefix(model["geom"],model["rig"],model["net"],p,est,shots)
    assert torch.equal(quiet[:,:,:3],flex[:,:,:3])
    off=forecast16(model["geom"],model["net"],p,est)
    log=[]
    for kind,signal in zip(("quiet","flex"),(quiet,flex)):
        on=adaptive(model,p,est,shots[kind],opt,"always")
        for method in ("trust","rms"):
            y=adaptive(model,p,est,shots[kind],opt,method)
            assert torch.equal(y["prob"],model["trust"](signal).sigmoid()) and torch.equal(y["rms"],rms(signal))
            for key in ("x","v","first","energy","contact","impulse"):
                mask=y["active"].view(-1,*([1]*(y[key].ndim-1)))
                assert torch.equal(torch.where(mask,on[key],off[key]),y[key]),key
            log.append(dict(case=kind,mode=method,n=int(y["active"].sum())))
    return dict(equal=True,blank=True,history=True,routing=log)


@torch.no_grad()
def guard(stage,seed):
    from predict17 import run3,run_sheet
    assert not (R/"lock.json").exists() and seed in (101,102)
    strict()
    model=models(stage,seed,False)
    opt=read(R/"strategy.json")["policy"]
    if stage==17:
        v=check17(model,opt)
        trial=run_sheet(model,sheet("dev"),opt,seed)
    else:
        i=32*(seed-101)
        d=specimen(model["m"],"dev",i)
        frames=images(model["rig"],d,"dev",i)
        v=check3(model,d,frames,opt)
        trial=run3(model,d,frames,opt,seed,"dev")
    return dict(status="PASS",source="dev",seed=seed,stage=stage,strategy=digest(R/"strategy.json"),
                audit=v,work_units=trial["jobs"]*64,logs=trial["logs"])


if __name__=="__main__":
    choose()
