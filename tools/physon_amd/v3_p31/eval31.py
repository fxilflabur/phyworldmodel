"""Locked inference and diagnostics. Every time window ends at a known origin. No fitting."""
import gc
import math
import time
from pathlib import Path
import numpy as np
import torch
from common import W,S,DT,pack,digest,read_json,save_json,now
import model31 as M

METRICS=("pos","vel","com")
TEST_BATCH=64
CONTROLS=("truncate","shuffle","clock")
LAGS=(1,4,8,16)
SHUFFLE_SEED=2026122621


def load(seed):
    from freeze31 import check_lock
    lock=check_lock()
    panel=read_json(W/"records/panel.json")
    assert panel["lock_sha"]==digest(W/"records/lock.json")
    for arm in lock["arms"]:
        name=f"{arm}_{seed}.pt"
        root=M.Q if arm=="AP" else S
        assert digest(root/"models"/name)==lock["weights"][name]
    file=S/"data/blind.pt"
    assert digest(file)==panel["heldout_sha"]
    raw=pack(file)
    data=M.data_from(raw)
    hold=dict(data,res=raw["held_res"].cuda(),external=raw["held_ext"].cuda())
    assert torch.equal(data["res"][:,:25],hold["res"][:,:25])
    assert torch.equal(data["external"][:,:25],hold["external"][:,:25])
    return lock,data,hold


def physical_reference(axis,ext):
    # 40x40 grid in lattice coordinates. Parents contain 16 equal-mass nodes.
    base=torch.arange(10,device=axis.device,dtype=torch.float32)*4-18.
    grid=torch.stack(torch.meshgrid(base,base,indexing="ij"),-1).view(1,1,100,2)
    return grid+ext[:,:,None,:1]*.1*axis[:,None]


def forward(net,data,i,t,control="full",shuffle=None,cpu=False):
    x,state,ext=M.features(data,i,t,net.kind,control,shuffle)
    with torch.amp.autocast("cuda",dtype=torch.bfloat16,enabled=not cpu):
        y,_=net(x,state,ext,aux=False)
    physical=physical_reference(data["axis"][i],ext)+y[...,:2]
    return y,physical


def err_stats(y,truth):
    d=y-truth
    return torch.stack((d[...,:2].norm(dim=-1).mean(-1),d[...,2:].norm(dim=-1).mean(-1)/DT,
                        d[...,2:].mean(-2).norm(dim=-1)/DT),-1)


def prefix_shuffle(count,device):
    rng=np.random.default_rng(SHUFFLE_SEED)
    orders=np.stack([rng.permutation(15) for _ in range(count)])
    assert np.all(np.sort(orders,axis=1)==np.arange(15))
    return torch.tensor(orders,device=device,dtype=torch.long)


@torch.no_grad()
def score_raw(net,data,hold,batch=TEST_BATCH,cpu=False):
    device=data["res"].device
    n=len(data["res"])
    i,t=M.batch_ids(n,device)
    order=prefix_shuffle(len(i),device)
    vectors={k:[] for k in ["normal","truncate","clock","shuffle","control_effect","held"]}
    effects=[]
    physical=[]
    max_dev=0.
    for j in range(0,len(i),batch):
        sl=slice(j,j+batch)
        ii,tt=i[sl],t[sl]
        truth=M.targets(data,ii,tt)
        y,x=forward(net,data,ii,tt,cpu=cpu)
        assert y.shape==(len(ii),16,100,4)
        vectors["normal"].append(err_stats(y,truth))
        physical.append(x[:,[0,3,7,15]].abs().amax())
        v=y[...,2:]
        r=torch.cat([data["res"][ii,tt][:,None],y[...,:2]],1)
        max_dev=max(max_dev,float(((r[:,1:]-r[:,:-1])-v).abs().max()))
        shift=[]
        for ck in CONTROLS:
            alternate,_=forward(net,data,ii,tt,control=ck,shuffle=order[sl],cpu=cpu)
            vectors[ck].append(err_stats(alternate,truth))
            shift.append((alternate[...,:2]-y[...,:2]).norm(dim=-1).mean(-1))
        effects.append(torch.stack(shift,-1))
    # At 24 the two trajectories have an identical state and history, only the control branches.
    for j in range(0,n,batch):
        idx=torch.arange(j,min(j+batch,n),device=device)
        tt=torch.full_like(idx,24)
        y,x=forward(net,data,idx,tt,cpu=cpu)
        yh,xh=forward(net,hold,idx,tt,cpu=cpu)
        ref=M.targets(data,idx,tt)
        target=M.targets(hold,idx,tt)
        vectors["held"].append(err_stats(yh,target))
        du=xh-x
        future=tt[:,None]+data["offsets"]
        ref_delta=(hold["external"][idx[:,None],future,0]-data["external"][idx[:,None],future,0])*.1
        actual=(target[...,:2]-ref[...,:2])+ref_delta[:,:,None,None]*data["axis"][idx,None]
        assert torch.isfinite(actual).all()
        errors=(target[...,:2]-ref[...,:2])-(yh[...,:2]-y[...,:2])
        vectors["control_effect"].append(torch.stack((du.norm(dim=-1).mean(-1),actual.norm(dim=-1).mean(-1),
                                                     errors.norm(dim=-1).mean(-1)),-1))
    result={}
    for key,seq in vectors.items():
        a=torch.cat(seq,0)
        if key not in ("held","control_effect"):
            a=a.reshape(n,5,16,3)
        result[key]=a.cpu().numpy()
    result["output_shift"]=torch.cat(effects).reshape(n,5,16,3).cpu().numpy()
    if net.kind in ("AP","F","R","Tnow"):
        assert np.max(result["output_shift"])==0.
    return result,dict(integration_max=max_dev,peak_abs_x=float(torch.stack(physical).max()))


def score(arm,seed):
    start=now()
    locked,data,hold=load(seed)
    assert arm in locked["arms"]
    net=M.model(arm,seed,trained=True).eval()
    t0=now()
    metrics,checks=score_raw(net,data,hold)
    t1=now()
    nonfinite=sum(int((~np.isfinite(x)).sum()) for x in metrics.values())
    file=S/f"stats/{arm}_{seed}.npz"
    with file.open("xb") as f:
        np.savez_compressed(f,**metrics)
    if nonfinite:
        raise RuntimeError(f"nonfinite in {arm}/{seed}: {nonfinite}, retained original results")
    return dict(arm=arm,seed=seed,checks=checks,nonfinite=nonfinite,origins=1280,
                panel_sha=digest(W/"records/panel.json"),metrics_sha=digest(file),
                prepare_s=t0-start,forward_and_scoring_s=t1-t0,total_s=now()-start,
                windows_per_s=1280/(t1-t0),mean=metrics["normal"].astype(float).mean((0,1)).tolist(),
                held_mean=metrics["held"].astype(float).mean(0).tolist(),
                intervention=metrics["control_effect"].astype(float).mean(0).tolist(),
                shift=metrics["output_shift"].astype(float).mean((0,1)).tolist())


def timing_ids(n,seed,batch,device):
    # One live origin per family per batch. Cycle all five starts before any reuse.
    gen=np.random.default_rng(4017+seed)
    orders=np.concatenate([gen.permutation(n) for _ in M.TEST_TIMES])
    times=np.repeat(M.TEST_TIMES,n)
    return [(torch.tensor(orders[j:j+batch],device=device),torch.tensor(times[j:j+batch],device=device))
            for j in range(0,len(orders),batch)]


@torch.no_grad()
def measure_arm(net,data,ids,mode):
    ii,tt=[v.clone() for v in ids[0]]
    def call():
        return forward(net,data,ii,tt)
    if mode=="graph":
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(4):
                call()
        torch.cuda.current_stream().wait_stream(s)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out=call()
        def run():
            graph.replay()
            return out
    else:
        run=call
    def one(idx):
        ii.copy_(idx[0])
        tt.copy_(idx[1])
        return run()
    for pair in ids[:8]:
        val=one(pair)
    torch.cuda.synchronize()
    reference=call()
    drift=max(float((a-b).abs().max()) for a,b in zip(val,reference))
    assert drift<.00001,drift
    del val,reference
    gpu_ms=[]
    host_ms=[]
    torch.cuda.synchronize()
    for pair in ids[8:]:
        a=torch.cuda.Event(enable_timing=True)
        b=torch.cuda.Event(enable_timing=True)
        stamp=time.perf_counter_ns()
        a.record()
        out_state,physical=one(pair)
        b.record()
        b.synchronize()
        host_ms.append((time.perf_counter_ns()-stamp)*1.e-6)
        gpu_ms.append(a.elapsed_time(b))
        del out_state,physical
    return dict(warm=8,reps=len(gpu_ms),host_ms=host_ms,cuda_ms=gpu_ms,parity=drift,
                p50_ms=float(np.median(host_ms)),p95_ms=float(np.quantile(host_ms,.95)),
                cuda_p50_ms=float(np.median(gpu_ms)),windows=len(gpu_ms)*len(ii),
                effective_per_s=1000.*len(ii)*len(host_ms)/sum(host_ms))


def cost(seed):
    tick=now()
    locked,data,hold=load(seed)
    del hold
    ordering=list(np.roll(list(locked["arms"]),seed-42))
    times=[]
    for batch in (1,32):
        ids=timing_ids(256,seed,batch,"cuda")[:(72 if batch==1 else 40)]
        for mode in ("eager","graph"):
            for arm in (ordering if mode=="eager" else list(reversed(ordering))):
                arm=str(arm)
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                base=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                net=M.model(arm,seed,trained=True).eval()
                rec=measure_arm(net,data,ids,mode)
                peak=torch.cuda.max_memory_allocated()
                rec.update(arm=arm,mode=mode,batch=batch,seed=seed,
                           peak_alloc_mib=(peak-base)/2**20,total_peak_mib=peak/2**20,
                           shared_mib=base/2**20)
                assert rec["peak_alloc_mib"]>0
                times.append(rec)
                del net
        del ids
    return dict(seed=seed,times=times,wall_s=now()-tick,order=[str(x) for x in ordering])


@torch.no_grad()
def dev_preflight(seed):
    # Validate numerical parity and memory accounting on previously seen validation families only.
    data=M.old_data("dev")
    checks={}
    for arm in (*M.ARMS,"Tnow"):
        net=M.model(arm,seed).eval()
        if arm in M.ARMS[1:]:
            net.load_state_dict(pack(S/f"work/{arm}_{seed}.pt"))
        z={}
        for b in (1,32):
            ids=timing_ids(77,seed,b,"cuda")[:10]
            for mode in ("eager","graph"):
                rec=measure_arm(net,data,ids,mode)
                z[f"{b}_{mode}"]=rec["parity"]
        checks[arm]=z
        print("DEV_INFERENCE",arm,z,flush=True)
        del net
        gc.collect()
    assert not (S/"data/blind.pt").exists()
    return dict(heldout_access=False,checks=checks)


def execute(name,seed):
    if name=="inferenceCheck":
        return dev_preflight(seed)
    return cost(seed) if name=="cost" else score(name[5:],seed)
