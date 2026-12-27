"""Autonomous volume rollouts; reference trajectories and labels are scoring-only."""
import numpy as np
import torch
import core32 as C
from gate32 import R,S,read,digest
from bodies10 import Mesh3,model_inputs,STEPS,DT,ids
from dynamics10 import evolve
from pilot7 import elapsed
from train10 import trained
from world4 import strict

ARMS=("multi","homogeneous","ghost","uncut")
SCORE10=("pos","vel","window","tail","p95_point","projectile","target","z_error",
         "tp","fp","fn","inter_tp","inter_fp","inter_fn","true_breaks","pred_breaks","hit","true_hit",
         "onset_err","contact_match","impulse","true_impulse","impulse_error","overlap","kin_abs","kin_bias",
         "kin_fraction","true_fraction","relative_impulse","tgt_travel","oriented_deflection","fracture_timing")


def metrics(m,d,y,t):
    ref=t["x"]
    err=(y["x"]-ref).norm(dim=-1)
    end=err[:,-1]
    actual=t["first"]<=STEPS
    pred=y["first"]<=STEPS
    tp=actual&pred
    fp=~actual&pred
    fn=actual&~pred
    inter=ids(m,d)[0]==1
    hit=y["hit"]<=STEPS
    true_hit=t["hit"]<=STEPS
    impulse=(y["impulse"]-t["impulse"]).abs()
    initial=t["energy"][:,0]
    diff=(y["energy"][:,-1]-t["energy"][:,-1])/initial
    target=(ref[:,-1,:m.bound]-ref[:,0,:m.bound]).mean(1)
    drive=d["v"][:,m.bound:].mean(1)
    perp=target-torch.nn.functional.normalize(drive,dim=1)*(target*torch.nn.functional.normalize(drive,dim=1)).sum(1,keepdim=True)
    z=[end.mean(1),(y["v"][:,-1]-t["v"][:,-1]).norm(dim=-1).mean(1),err[:,1:].mean((1,2)),
       err[:,-10:].mean((1,2)),torch.quantile(end,.95,1),end[:,m.bound:].mean(1),end[:,:m.bound].mean(1),
       (y["x"][:,-1,:,2]-ref[:,-1,:,2]).abs().mean(1),tp.sum(1),fp.sum(1),fn.sum(1),
       (tp&inter).sum(1),(fp&inter).sum(1),(fn&inter).sum(1),actual.sum(1),pred.sum(1),hit,true_hit,
       (y["hit"]-t["hit"]).abs()*DT,hit==true_hit,y["impulse"],t["impulse"],impulse,y["overlap"],
       diff.abs(),diff,y["energy"][:,-1]/initial,t["energy"][:,-1]/initial,
       impulse/t["impulse"].clamp_min(1.e-6),target.norm(dim=-1),perp.norm(dim=-1),
       ((y["first"]-t["first"]).abs()*tp).sum(1)*DT]
    assert len(z)==len(SCORE10)
    arr=torch.stack([a.double() for a in z],1)
    assert arr.isfinite().all()
    return arr.cpu().numpy()


def run(job):
    from gatewave import assignment,volume_data
    strict()
    seed,batches=assignment(job)
    start=C.now()
    m=Mesh3("cuda")
    net=trained(seed)
    data=[]
    logs=[]
    warmup=0.
    for pos,b in enumerate(batches):
        tick=C.now()
        d,t,fine,g=volume_data(b)
        state=model_inputs(d)
        read_s=C.now()-tick
        if not pos:
            a=C.now()
            tmp=evolve(m,state,net)
            del tmp
            warmup=C.now()-a
        rows=dict(layout=d["layout"].cpu().numpy(),reference_fine=metrics(m,state,t,fine))
        times={}
        shift=(seed-101+b)%len(ARMS)
        order=ARMS[shift:]+ARMS[:shift]
        for k in order:
            y,v=elapsed(lambda:evolve(m,state,net,k))
            t0=C.now()
            rows[k]=metrics(m,state,y,t)
            rows[k+"_fine"]=metrics(m,state,y,fine)
            rows[k+"_curve"]=(y["x"]-t["x"]).norm(dim=-1).mean(-1).cpu().numpy()
            times[k]=dict(**v,post_s=C.now()-t0)
            del y
        logs.append(dict(batch=b,group=g,order=order,paths=times,read_s=read_s,seconds=C.now()-tick))
        data.append(rows)
        print("SOLID",seed,b,g,round(C.now()-tick,3),flush=True)
    f=S/f"stats/solid_{job}.npz"
    with f.open("xb") as z:
        np.savez_compressed(z,**{k:np.concatenate([r[k] for r in data]) for k in data[0]})
    n=len(batches)*64*len(ARMS)
    return dict(stage="FT10",seed=seed,blocks=batches,logs=logs,setup=warmup,hash=digest(f),
                panel=digest(R/"panel.json"),work_units=n,scored_steps=n*STEPS,seconds=C.now()-start)
