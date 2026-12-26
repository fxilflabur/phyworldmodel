"""Test-only matched-panel evaluation. Selection happens without labels; oracles run only after scoring."""
import numpy as np
import torch
from torch.nn import functional as F
import coarse
import fine
import policy
import stream
import small
from common import (W,S,CENTER,H,EVAL,DT,ALPHA,BETA,pack,now,digest,read_json,save_json,k_counts)
from downstream import E,PRIMARY

RATES=(0.,.2,1/3,.5,1.)
LABELS=("0","20","33","50","100")
METHODS=("original","matched","random","strain_abs","strain_active","oracle_nll","oracle_f1")
GROUPS=("nominal","stress")
ARMS=("A1","AM","AP","servo","hold_force")
N=256


def fetch(group):
    ds=pack(E/f"data/{group}.pt")
    gd={key:ds[key].cuda() for key in ("feat","res","external","axis","obs")}
    gd["offsets"]=torch.arange(1,17,device="cuda")
    top={k:v.cuda() for k,v in pack(E/"data/topology.pt").items()}
    top.update(nodes=ds["nodes"].flatten(0,1).cuda(),edges=ds["edges"].flatten(0,1).cuda(),
               external=ds["load"].flatten(0,1).cuda())
    center={k:v for k,v in top.items()}
    center["blocks"]=top["central_edges"]
    cidx=torch.tensor([i*12+j for i in range(4,8) for j in range(4,8)],device="cuda")
    center["nodes_in_patch"]=top["nodes_in_patch"][:,cidx]
    for name in ("ls","ld"):
        ij=top[name][top["cm"]]
        center[name]=(ij//12-4)*4+ij%12-4
    center["lr"]=top["lr"][top["cm"]]
    return gd,top,center,ds


def load_models(seed):
    old=read_json(PRIMARY/"records/seal.json")
    other=read_json(W/"records/locked.json")
    for names,base in [(old["artifacts"],S),(other["artifacts"],E)]:
        for name,sha in names.items():
            if f"_{seed}." in name:
                assert digest(base/"models"/name)==sha
    p,par=fine.setup_data()
    fc,cal=fine.fitted("FC",seed,p)
    tiny,tc=small.fitted(seed)
    new=policy.Router()
    new.load_state_dict(pack(E/"models"/f"newpolicy_{seed}.pt"))
    return par,fc,cal,tiny,tc,policy.fitted(seed),new.cuda().eval()


def history_force(data):
    i,t=coarse.origins(0,N)
    _,z,_=coarse.inputs_at(data,i,t)
    r,v,f=z.chunk(3,-1)
    f=f-f.mean(1,keepdim=True)
    frames=[]
    for _ in range(16):
        v=ALPHA*v+BETA*r+f
        r=r+v
        frames.append(torch.cat((r,v),-1))
    error=(torch.stack(frames,1)-coarse.truth_at(data,i,t,16))[:,[h-1 for h in H]]
    pos=error[...,:2].norm(dim=-1).mean(-1)
    momentum=(error[...,2:].mean(-2)/DT).norm(dim=-1)
    return torch.stack((pos,momentum),dim=-1).view(N,8,4,2).mean(1).cpu().numpy()


@torch.no_grad()
def dynamics(data,seed):
    net=coarse.model()
    result={}
    for arm in ("A1","AM","AP"):
        net.load_state_dict(pack(S/f"models/{arm}_{seed}.pt"))
        vals=coarse.forecast(net,data,0,N,arm=="AP",baselines=arm=="A1")
        result[arm]=vals["main"].mean(1)
        if arm=="A1":
            result["servo"]=vals["servo"].mean(1)
    result["hold_force"]=history_force(data)
    return np.stack([result[k] for k in ARMS]),net


def coarse_h(net,data):
    i,t=coarse.origins(0,N)
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        return torch.cat([net.encode(coarse.inputs_at(data,ids,ts)[0])[:,list(CENTER)].float()
                          for ids,ts in zip(i.split(32),t.split(32))])


@torch.no_grad()
def all_metrics(models,hidden,top,center,ds):
    par,fc,cal,tiny,tc,_,_=models
    cm=torch.where(top["cm"])[0]
    low_l,low_t,high,active=[],[],[],[]
    ids=torch.arange(N*8*36,device="cuda")
    for off,ix in enumerate(ids.split(256)):
        row,b=ix//36,ix%36
        x,e=stream.patch(top,row,b,par)
        c=e[:,cm].contiguous()
        if off in (0,10,32):
            _,check=stream.patch(center,row,b,par)
            assert torch.allclose(c,check,atol=.001,rtol=.0001)
        active.append(c[:,:,0]>.5)
        low_l.append(c[:,:,5])
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            low_t.append(tiny.logits(c))
            hazard=fc(x,e,hidden[row,b])[0]
        high.append(fine.survival_prob_and_logit(hazard[:,cm])[1])
    mask=torch.cat(active)
    true=ds["ystep"].reshape(len(mask),-1).cuda()
    assert (mask|~true).all()
    def count(seq,c):
        return policy.block_metrics(torch.cat(seq),true,mask,c)[...,:5].double()
    return count(low_l,cal["base"]),count(low_t,tc),count(high,cal["fine"])


def f1_value(total):
    return 2*total[...,0]/(2*total[...,0]+total[...,1]+total[...,2]).clamp_min(1.)


def f1_oracle(low,high,k):
    # Fractional program: max_S (2TP)/(2TP+FP+FN), fixed cardinality within every origin.
    diff=high-low
    num=2*diff[...,0]
    den=num+diff[...,1]+diff[...,2]
    lam=f1_value(low.sum((0,1)))
    for iteration in range(24):
        mask=policy.select(num-lam*den,k)
        total=(low+mask[...,None]*diff).sum((0,1))
        new=f1_value(total)
        if float((new-lam).abs())<1e-12:
            return mask,iteration+1
        lam=new
    raise RuntimeError("F1 fractional solver failed to converge")


@torch.no_grad()
def costs(h,models,cheap,high,ranks,seed):
    _,_,_,_,_,router,matched=models
    g=torch.Generator(device=h.device).manual_seed(seed+250000)
    order=torch.rand(32,len(h),36,device=h.device,generator=g).argsort(-1)
    slot=torch.empty_like(order)
    slot.scatter_(2,order,torch.arange(36,device=h.device).expand_as(order))
    rows=[]
    iters=[]
    for rate in RATES:
        k=torch.as_tensor(k_counts(len(h),rate),device=h.device)
        opt,steps=f1_oracle(cheap,high,k)
        iters.append(steps)
        masks=[policy.select(router(h,k/36.)[0],k),policy.select(matched(h,k/36.)[0],k),
               (slot<k[None,:,None]).float().mean(0),policy.select(ranks[...,0],k),
               policy.select(ranks[...,1],k),policy.select(cheap[...,4]-high[...,4],k),opt]
        out=[]
        for m in masks:
            assert (m.sum(1)==k).all()
            out.append((cheap+(high-cheap)*m[...,None]).sum(1).view(N,8,5).sum(1))
        val=torch.stack(out,1)
        total=val.sum(0)
        assert (total[:,4]>=total[-2,4]-1.e-6).all()
        assert (f1_value(total)<=f1_value(total[-1])+1.e-9).all()
        rows.append(val)
    return torch.stack(rows,1).cpu().numpy(),iters


def trial(seed):
    start=now()
    models=load_models(seed)
    notes={}
    files={}
    for group in GROUPS:
        data,top,center,ds=fetch(group)
        a,net=dynamics(data,seed)
        h=coarse_h(net,data)
        lr,tiny,high=all_metrics(models,h,top,center,ds)
        rank=ds["ranks"].flatten(0,1).cuda()
        ls,li=costs(h,models,lr,high,rank,seed)
        ts,ti=costs(h,models,tiny,high,rank,seed)
        files[group+"_a"]=a
        files[group+"_b"]=np.stack([ls,ts])
        assert np.isfinite(a).all() and np.isfinite(ls).all() and np.isfinite(ts).all()
        notes[group]=dict(active=int(lr[...,3].sum()),positive=int((lr[...,0]+lr[...,2]).sum()),
                          f1_solver_steps=li+ti,origins=N*8,elapsed_s=now()-start)
        del data,top,center,ds,h,net
    path=E/f"stats/trial_{seed}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,**files)
    return dict(seed=seed,groups=notes,stats_sha=digest(path),wall_s=now()-start)

@torch.no_grad()
def latency(seed):
    begin=now()
    par,fc,cal,tiny,tc,orig,new=load_models(seed)
    data,top,center,ds=fetch("nominal")
    mask=top["edges"][:,top["central_edges"],0]>.5
    truth=ds["ystep"].flatten(0,1).cuda()
    i,t=coarse.origins(0,N)
    seq=torch.arange(len(i),device="cuda")
    net=coarse.model()
    net.load_state_dict(pack(S/f"models/AP_{seed}.pt"))
    net.eval()
    blocks=torch.as_tensor(CENTER,device="cuda")
    cm=torch.where(top["cm"])[0]
    all_b=torch.arange(36,device="cuda").repeat(32)
    all_r=torch.arange(32,device="cuda").repeat_interleave(36)
    out=[]
    ready=now()
    assert len(i)%32==0 and stream.BATCH==32
    def step(plan,branch,rate):
        s,e,k,r,c=plan
        before,key,sel,last=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
        before.record()
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            h=net.encode(coarse.inputs_at(data,i[s:e],t[s:e])[0]).float()[:,blocks]
        if rate==1.:
            low=torch.empty((32,36,len(cm)),device="cuda")
        elif branch=="tiny":
            _,ex=stream.patch(center,seq[s:e][all_r],all_b,par)
            with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                z=tiny.logits(ex).view(32,36,-1)
            low=z*tc["scale"]+tc["bias"]
        else:
            x=top["edges"][s:e][:,top["central_edges"],7]
            z=((x*5).half().float()*(par["slope"]/5.)+par["bias"]).clamp(-30,30).half().float()
            low=z*cal["base"]["scale"]+cal["base"]["bias"]
        key.record()
        if 0<rate<1.:
            score=(new if branch=="tiny" else orig)(h,k/36.)[0]
            chosen=torch.argsort(score,dim=1,descending=True,stable=True)[r,c]
        else:
            chosen=c
        sel.record()
        if len(r):
            nx,ex=stream.patch(top,seq[s:e][r],chosen,par)
            context=h[r,chosen]
            result=[]
            for off in range(0,len(r),256):
                sl=slice(off,off+256)
                with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                    hazard=fc(nx[sl],ex[sl],context[sl])[0]
                result.append(fine.survival_prob_and_logit(hazard[:,cm])[1])
            low[r,chosen]=torch.cat(result)*cal["fine"]["scale"]+cal["fine"]["bias"]
        last.record()
        return (before,key,sel,last),low,chosen
    configs=[(branch,rate) for rate in RATES for branch in (("full",) if rate==1. else ("lr","tiny"))]
    for j in np.random.default_rng(seed).permutation(len(configs)):
        branch,rate=configs[j]
        plan=stream.selection_plan(rate,len(i))
        for batch in plan[:3]:
            step(batch,branch,rate)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tick=now()
        rows=[step(batch,branch,rate) for batch in plan]
        wall=now()-tick
        ev=np.asarray([[v[j].elapsed_time(v[j+1]) for j in range(3)] for v,_,_ in rows])
        lg=torch.cat([v for _,v,_ in rows])
        used=torch.zeros(len(i),36,1,dtype=torch.bool,device="cuda")
        for batch,(_,_,chosen) in zip(plan,rows):
            used[batch[0]+batch[3],chosen]=True
        calls=int(used.sum())
        assert calls==round(len(i)*36*rate)
        low_thr=tc["threshold"] if branch=="tiny" else cal["base"]["threshold"]
        binary=lg>=torch.where(used,cal["fine"]["threshold"],low_thr)
        cost=F.binary_cross_entropy_with_logits(lg,truth.float(),reduction="none")
        f1=2*((binary&truth)&mask).sum()/((binary&mask).sum()+(truth&mask).sum()).clamp_min(1)
        assert torch.isfinite(lg).all()
        out.append(dict(branch=branch,budget=LABELS[RATES.index(rate)],origins=len(i),batch=32,calls=calls,
                        wall_s=wall,origins_per_s=len(i)/wall,stage_ms=ev.sum(0).tolist(),
                        p95_ms=float(np.quantile(ev.sum(1),.95)),peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                        f1=float(f1),nll=float(cost[mask].double().mean())))
    return dict(seed=seed,setup_s=ready-begin,wall_s=now()-begin,rows=out)


def execute(arm,seed):
    if arm=="trial":
        return trial(seed)
    return latency(seed)


def seal():
    from datetime import datetime,timezone
    artifacts={}
    for phase in ("tiny","newpolicy"):
        for seed in range(42,47):
            rec=read_json(W/f"records/{phase}/{phase}_{seed}.json")["result"]
            file=E/f"models/{phase}_{seed}.pt"
            assert rec["weights_sha"]==digest(file)
            artifacts[file.name]=rec["weights_sha"]
            if phase=="tiny":
                file=file.with_suffix(".json")
                assert read_json(file)==rec["calibration"]
                artifacts[file.name]=digest(file)
    for grp in GROUPS:
        assert digest(E/f"data/{grp}.pt")==read_json(W/"records/panel.json")[grp]["sha256"]
    path=W/"records/locked.json"
    assert not path.exists()
    save_json(path,dict(at=datetime.now(timezone.utc).isoformat(),artifacts=artifacts,
                        primary_sha=digest(PRIMARY/"records/seal.json"),protocol_sha=digest(W/"protocol/PROTOCOL-v0.3-P2-review.md")))
    print("Independent models locked",len(artifacts))


if __name__=="__main__":
    seal()
