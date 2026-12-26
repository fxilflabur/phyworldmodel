"""Causal P3.2Y forecasts and material scoring, with an isolated label-opening boundary."""
import numpy as np
import torch
import core32 as C
import panel
from run32 import configure
from engine32 import user_inputs,forecast,Mode
from datax import restored
from inspectx import timed,physical_settings
from advance import hybrid
from measurex import scene,truth
from sampling import ensemble
from rollx import material_roll

FIELDS=("n","known","total_width","total_error","inside","measured_err","measured_inside","measured_width",
        "missed_error","missed_inside","missed_width","changed","future_known","brier","count_saturated",
        "mean_q","sd_q")


def dump(name,values):
    f=C.S/f"stats/{name}.npz"
    with f.open("xb") as stream:
        np.savez_compressed(stream,**values)
    return C.digest(f)


def pack_row(parts):
    assert len(parts)==5 and all(set(s)==set(parts[0]) for s in parts)
    return {k:np.concatenate([v[k] for v in parts],0) for k in parts[0]}


@torch.no_grad()
def evaluate(arm,seed):
    configure()
    tick=C.now()
    panel.check()
    policy=panel.xpolicy(arm,seed)
    m=C.Mesh()
    nets,settings=restored(arm,seed)
    orig,beta=physical_settings(settings)
    assert orig==policy["original"]
    new=policy["policy"]
    parts=[]
    groups=[]
    work=0
    cost=0
    for batch in range(5):
        start=C.now()
        data=panel.load(batch)
        ready=C.now()
        rows={"mode":data["mode"].cpu().numpy()}
        timings=[]
        for at in ((76,128) if arm=="D" else (76,)):
            prefix,drive=user_inputs(data,at)
            key=f"o{at//4}_"
            rows[key+"valid"]=truth(data,at)[1].cpu().numpy()
            for label in ("record","write","policy","hybrid"):
                if label=="hybrid" and arm!="D":
                    continue
                if label=="policy" and new==orig:
                    continue
                torch.cuda.reset_peak_memory_stats()
                if label=="hybrid":
                    y,perf=timed(lambda:hybrid(m,nets,prefix,drive,at,orig,beta))
                    scale=None
                else:
                    p=new if label=="policy" else orig
                    y,perf=timed(lambda:forecast(m,nets,prefix,drive,at,Mode(label!="record"),**p,beta=beta))
                    scale=policy["score_scale"] if label=="policy" else orig["scale"]
                t=C.now()
                rows[key+label]=scene(m,y,data,scale,at)
                if label=="write" and new==orig:
                    rows[key+"policy"]=scene(m,y,data,policy["score_scale"],at)
                perf.update(name=key+label,steps=256-at,score_s=C.now()-t)
                timings.append(perf)
                cost+=64*(256-at)
                work+=64
                del y
        parts.append(rows)
        groups.append(dict(offset=batch*64,load_s=ready-start,branches=timings,total_s=C.now()-start))
        print("CONFIRM",arm,seed,batch,round(groups[-1]["total_s"],3),flush=True)
    sha=dump(f"compare{arm}_{seed}",pack_row(parts))
    return dict(arm=arm,seed=seed,n=320,weights=settings["fit_hash"],panel=C.digest(C.RECORDS/"confirm.json"),
                new=new,original=orig,scale=policy["score_scale"],same=(new==orig),groups=groups,
                stats_sha=sha,work_units=work,scored_steps=cost,elapsed_s=C.now()-tick)


def evaluate_material(post,truth_field,data,at,event_probability):
    active=data["first"]>at
    changed=active&(data["first"]<=256)
    measured=post.measured
    rest=active&~measured
    err=(post.mid-truth_field).abs()
    hit=(post.lo<=truth_field)&(truth_field<=post.hi)
    width=post.hi-post.lo
    assert not (measured&~active).any()
    brier=(event_probability-changed.float()).square()
    values=(active,measured,width*active,err*active,hit&active,err*measured,hit&measured,width*measured,
            err*rest,hit&rest,width*rest,changed,changed&measured,brier*active,(width==0.)&active,
            post.center,post.center_sd)
    assert len(values)==len(FIELDS)
    v=torch.stack([z.double().sum(1) for z in values],1)
    assert torch.isfinite(v).all()
    return v.cpu().numpy()


@torch.no_grad()
def material_study(batch):
    configure()
    lock=panel.check()
    started=C.now()
    m=C.Mesh()
    data=panel.load(batch)
    rows={"mode":data["mode"].cpu().numpy()}
    stash={}
    logs=[]
    cost=0
    work=0
    load_s=C.now()-started
    for at in (76,128):
        obs,drive=user_inputs(data,at)
        key=f"o{at//4}_"
        rows[key+"valid"]=truth(data,at)[1].cpu().numpy()
        stiff=torch.full_like(obs["first"],2.,dtype=torch.float32)
        crit=torch.full_like(stiff,.095*.755)
        torch.cuda.reset_peak_memory_stats()
        y,perf=timed(lambda:material_roll(m,obs,drive,at,stiff,crit))
        t=C.now()
        rows[key+"constant"]=scene(m,y,data,at=at)
        perf.update(name=key+"constant",steps=256-at,score_s=C.now()-t)
        logs.append(perf)
        del y
        work+=64
        cost+=64*(256-at)
        for visible in (False,True):
            group=key+("visible_" if visible else "hidden_")
            # The masked model receives no target or damage tensor.
            view=obs if visible else {k:obs[k] for k in ("x","first")}
            torch.cuda.reset_peak_memory_stats()
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            t0=C.now()
            a.record()
            results,peak,post,frequency=ensemble(m,view,drive,at,visible,910001+batch*97+at,lock["chunk"])
            b.record()
            pred_s=C.now()-t0
            for path,z in results.items():
                rows[group+path]=scene(m,z,data,at=at)
            stash[group]=(post,at,frequency)
            logs.append(dict(name=group+"set",n=64*17,steps=256-at,seconds=pred_s,cuda_ms=a.elapsed_time(b),
                             score_s=C.now()-t0-pred_s,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                             residual=peak.tolist(),violations=0))
            work+=64*17
            cost+=64*17*(256-at)
            del results,z,post,frequency
    # This is the only time true thresholds are read. Every rollout is already complete.
    prediction_end=C.stamp()
    field=panel.load(batch,scoring_only=True)["crit"]
    opened=C.stamp()
    for name,(post,at,freq) in stash.items():
        rows[name+"estimates"]=evaluate_material(post,field,data,at,freq)
    sha=dump(f"belief_{batch}",rows)
    return dict(batch=batch,n=64,chunk=lock["chunk"],panel=C.digest(C.RECORDS/"confirm.json"),
                prediction_end=prediction_end,labels_opened=opened,load_s=load_s,branches=logs,
                stats_sha=sha,work_units=work,scored_steps=cost,elapsed_s=C.now()-started)
