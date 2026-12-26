"""Fixed 608-window updates with matched seed/order. Pilot, real-input throughput and blind fitting."""
import gc
import hashlib
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from common import W,S,now,read_json,save_json,digest,cpu_state
import model31 as M

BATCH=608
MICROS=(38,76,152,304,608)
LR=.002
EPOCHS=48
HIDX=[0,3,7,15]


class Stepper:
    """Replay one microbatch. Accumulate into persistent gradients, then clip once per logical batch."""
    def __init__(self,net,loss,micro,graph):
        self.net=net
        self.loss=loss
        self.ids=torch.arange(micro,device="cuda")
        self.params=list(net.parameters())
        self.opt=torch.optim.AdamW(self.params,lr=LR,weight_decay=.0001,fused=True)
        self.micro=micro
        self.graph=None
        self.nparts=BATCH//micro
        if graph:
            other=torch.cuda.Stream()
            other.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(other):
                for _ in range(3):
                    self.opt.zero_grad(set_to_none=False)
                    self._backward()
            torch.cuda.current_stream().wait_stream(other)
            self.opt.zero_grad(set_to_none=False)
            assert all(p.grad is not None for p in self.params)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_loss=self._backward()
            self.opt.zero_grad(set_to_none=False)

    def _backward(self):
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            y=self.loss(self.net,self.ids)
        (y/self.nparts).backward()
        return y.detach()

    def __call__(self,order,progress):
        n=order.numel()
        self.opt.zero_grad(set_to_none=False)
        total=torch.zeros((),device="cuda")
        for ix in order.split(self.micro):
            if len(ix)==self.micro and n==BATCH:
                self.ids.copy_(ix)
                if self.graph is not None:
                    self.graph.replay()
                    y=self.static_loss
                else:
                    y=self._backward()
                total.add_(y,alpha=1./self.nparts)
            else:
                # Pilot tail only. Never duplicate windows for divisibility.
                with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                    y=self.loss(self.net,ix)
                (y*(len(ix)/n)).backward()
                total.add_(y.detach(),alpha=len(ix)/n)
        grad=torch.nn.utils.clip_grad_norm_(self.params,2.,foreach=True)
        self.opt.param_groups[0]["lr"]=LR*(.02+.98*.5*(1+math.cos(math.pi*progress)))
        self.opt.step()
        return total,grad.detach()


def unit_probe(kind,seed,data,orders,micro,graph,warm,reps,kernel=None):
    gc.collect()
    torch.cuda.empty_cache()
    begin=now()
    torch.cuda.reset_peak_memory_stats()
    net=M.model(kind,seed)
    if kernel is not None:
        net.delta.kernel=kernel
    step=Stepper(net,M.objective(data),micro,graph)
    setup=now()-begin
    trace=torch.empty((len(orders),2),device="cuda")
    events=[]
    for j,idx in enumerate(orders):
        if j==warm:
            tick=now()
        if j>=warm:
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
        loss,norm=step(idx,j/(EPOCHS*30))
        trace[j,0]=loss
        trace[j,1]=norm
        if j>=warm:
            b.record()
            events.append((a,b))
    sec=now()-tick
    values=trace.cpu().numpy()
    assert np.isfinite(values).all() and len(events)==reps
    stats=dict(micro=micro,accumulate=BATCH//micro,graph=graph,logical_batch=BATCH,
               warm=warm,reps=reps,windows=BATCH*reps,setup_s=setup,wall_s=sec,
               samples_per_s=BATCH*reps/sec,cuda_ms=[a.elapsed_time(b) for a,b in events],
               peak_mib=torch.cuda.max_memory_allocated()/2**20,
               peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
               trace=values.tolist())
    print(kind,"graph",graph,"micro",micro,"speed",round(stats["samples_per_s"],1),
          "peak",round(stats["peak_mib"]),"s",round(sec,2),flush=True)
    return stats


def bench(kind,seed):
    fit=M.old_data("fit")
    g=torch.Generator(device="cuda").manual_seed(42264)
    warm,reps=2,5
    ix=torch.randperm(608*30,device="cuda",generator=g)[:BATCH*(warm+reps)]
    assert ix.unique().numel()==len(ix)
    orders=list(ix.split(BATCH))
    probes=[]
    skipped=[]
    free,total=torch.cuda.mem_get_info()
    cap=min(.84*total,.9*(free+torch.cuda.memory_reserved()))/2**20
    fixed=torch.cuda.memory_allocated()/2**20
    for n in MICROS:
        if probes:
            prev=probes[-1]
            predict=fixed+1.06*(prev["peak_mib"]-fixed)*n/prev["micro"]
            if predict>cap:
                skipped.append(dict(micro=n,why="estimated headroom",projected_mib=predict))
                continue
        try:
            probes.append(unit_probe(kind,seed,fit,orders,n,False,warm,reps))
        except torch.cuda.OutOfMemoryError:
            skipped.append(dict(micro=n,why="OOM in isolated profiling"))
            break
    assert probes
    # Compare graph replay to eager on identical parameters, samples and within-batch reductions.
    fastest=max(probes,key=lambda p:p["samples_per_s"])
    graph_candidates=[]
    for p in probes:
        if p["peak_mib"]>cap*.93:
            continue
        if p["micro"]!=fastest["micro"] and p["samples_per_s"]<fastest["samples_per_s"]*.55:
            continue
        trial=unit_probe(kind,seed,fit,orders,p["micro"],True,warm,reps)
        old=np.asarray(p["trace"])
        new=np.asarray(trial["trace"])
        rel=float(np.abs(new[:,0]-old[:,0]).mean()/np.abs(old[:,0]).mean())
        trial.update(relative_loss_error=rel,speedup=trial["samples_per_s"]/p["samples_per_s"],
                     qualified=bool(rel<.02 and trial["peak_mib"]<cap))
        graph_candidates.append(trial)
    best=max([fastest]+[v for v in graph_candidates if v["qualified"]],key=lambda p:p["samples_per_s"])
    if best["samples_per_s"]<1.02*fastest["samples_per_s"]:
        best=fastest
    return dict(arm=kind,seed=seed,eager=probes,graphs=graph_candidates,skipped=skipped,
                selected=dict(micro=best["micro"],graph=best["graph"],samples_per_s=best["samples_per_s"]),
                sample_id_sha256=hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest(),limit_mib=cap)


@torch.no_grad()
def validation(net,data,bs=76):
    net.eval()
    i,t=M.batch_ids(len(data["res"]))
    primary=[]
    for idx,ts in zip(i.split(bs),t.split(bs)):
        args=M.features(data,idx,ts,net.kind)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            pred,_=net(*args,aux=False)
        err=pred-M.targets(data,idx,ts)
        primary.append(err[:,HIDX,:,:2].norm(dim=-1).mean(-1))
    values=torch.cat(primary)
    assert torch.isfinite(values).all()
    return values.double().mean(0).cpu().tolist()


def stage(kind,seed,mode):
    start=now()
    dev=M.old_data("dev")
    if kind=="AP":
        net=M.model(kind,seed)
        val=validation(net,dev)
        return dict(arm=kind,seed=seed,trained=False,dev=val,selected_epoch=0,
                    model_hash=digest(M.AP_DIR/f"AP_{seed}.pt"),wall_s=now()-start)
    fit=M.old_data("fit")
    pilot=mode=="pilot"
    recipe=read_json(W/"protocol/recipe.json")
    cfg=recipe["arms"][kind if kind!="Tnow" else "T"]
    micro=cfg["micro"]
    if pilot:
        meta=read_json(W/"records/preflight.json")["pilot"]
        for d,sp in [(fit,"fit"),(dev,"dev")]:
            for k in ("res","axis","external","feat"):
                d[k]=d[k][meta[sp]]
    count=len(fit["res"])*30
    epochs,period=(2,1) if pilot else (EPOCHS,4)
    net=M.model(kind,seed)
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    step=Stepper(net,M.objective(fit),micro,cfg["graph"])
    g=torch.Generator(device="cuda").manual_seed(100*seed+73)
    updates=math.ceil(count/BATCH)
    assert pilot or (count==18240 and updates==30 and BATCH%micro==0)
    best=float("inf")
    scores=[]
    losses=[]
    order_list=[]
    train_s=0.
    dev_s=0.
    t0=now()
    start_update=None
    for ep in range(1,epochs+1):
        te=now()
        net.train()
        ids=torch.randperm(count,device="cuda",generator=g)
        order_list.append(ids)
        stats=torch.empty((updates,2),device="cuda")
        for j,idx in enumerate(ids.split(BATCH)):
            loss,grad=step(idx,((ep-1)*updates+j)/(epochs*updates))
            stats[j,0]=loss
            stats[j,1]=grad
            if start_update is None:
                start_update=time.time()
        train_s+=now()-te
        if not torch.isfinite(stats).all():
            raise RuntimeError(f"nonfinite {kind}/{seed} {ep}")
        losses.append([float(stats[:,0].mean()),float(stats[:,1].max())])
        if ep%period==0:
            td=now()
            v=validation(net,dev)
            dev_s+=now()-td
            scores.append(dict(epoch=ep,dev=v,train_s=train_s,elapsed_s=now()-start))
            if v[-1]<best:
                selected=ep
                best=v[-1]
                best_v=v
                state=cpu_state(net)
            print(kind,seed,ep,"dev16",round(v[-1],9),"train_s",round(train_s,1),"loss",round(losses[-1][0],6),flush=True)
    destination=S/("work" if pilot else "models")/f"{kind}_{seed}.pt"
    with destination.open("xb") as f:
        torch.save(state,f)
    permutation_sha=hashlib.sha256(torch.cat(order_list).cpu().numpy().tobytes()).hexdigest()
    return dict(arm=kind,seed=seed,trained=True,pilot=pilot,epochs=epochs,config=cfg,
                batch=BATCH,origins_per_epoch=count,updates=updates*epochs,train_s=train_s,
                dev_s=dev_s,first_update_unix=start_update,prep_s=t0-start,wall_s=now()-start,
                params=params,train_windows=epochs*count,rate=epochs*count/train_s,
                order_hash=permutation_sha,trace=losses,validation=scores,dev=best_v,
                selected_epoch=selected,weights_sha=digest(destination),ap_sha=digest(M.AP_DIR/f"AP_{seed}.pt"))


def execute(name,seed):
    if name=="benchKernel":
        from kernels31 import compare
        return compare(seed)
    if name.startswith("bench"):
        return bench(name[5:],seed)
    if name.startswith("pilot"):
        return stage(name[5:],seed,"pilot")
    if name.startswith("fit"):
        return stage(name[3:],seed,"fit")
    raise ValueError(name)
