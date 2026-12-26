"""Diagnostic execution. Ordinary predictions are finished before opening oracle material files."""
from functools import partial
import numpy as np
import torch
import core32 as C
from engine32 import user_inputs,Mode,forecast
from run32 import configure,pos_error
from datax import restored,calibration_data,load_dev
from rollx import Intervention,counterfactual,material_roll,propagate_damage,schedules,verified
from measurex import scene,truth,prefix_evidence,calibration_curve

GRID=(.25,.4,.55,.7,.85,.93,.97,.99)
AT=C.EARLY


def timed(fn):
    start=C.now()
    a=torch.cuda.Event(enable_timing=True)
    b=torch.cuda.Event(enable_timing=True)
    a.record()
    out=fn()
    b.record()
    seconds=C.now()-start
    verified(out)
    return out,dict(seconds=seconds,cuda_ms=a.elapsed_time(b),n=len(out["x"]),
                    peak_mib=torch.cuda.max_memory_allocated()/2**20,
                    residual=out["residual"].tolist(),violations=int(out["violations"].sum()))


def ordinary(m,models,view,policy,beta,write=True,stop=256):
    return forecast(m,models,*view,AT,Mode(write),**policy,beta=beta,stop=stop)


def physical_settings(cfg):
    return cfg["settings"],cfg["release"]["write"]["beta"]


def same_motion(y,z):
    return all(torch.equal(y[key],z[key]) for key in ("x","v"))


@torch.no_grad()
def benchmark(seed):
    configure()
    start=C.now()
    m=C.Mesh()
    nets,cfg=restored("D",seed)
    p,beta=physical_settings(cfg)
    data=calibration_data()
    view=user_inputs(data,AT)
    t=C.now()
    # Warm a 16-scene slice, then compare B16/B64 with the same 64 distinct sources.
    def slice_of(i,n):
        return tuple({k:v[i:i+n] for k,v in group.items()} for group in view)
    warm=ordinary(m,nets,slice_of(0,16),p,beta,stop=100)
    verified(warm)
    del warm
    torch.cuda.reset_peak_memory_stats()
    parts=[]
    reports=[]
    for i in range(0,64,16):
        y,rec=timed(lambda:ordinary(m,nets,slice_of(i,16),p,beta))
        parts.append({k:y[k] for k in ("x","first","v")})
        reports.append(rec)
        del y
    small={k:torch.cat([a[k] for a in parts]) for k in parts[0]}
    del parts
    torch.cuda.reset_peak_memory_stats()
    main,full=timed(lambda:ordinary(m,nets,view,p,beta))
    replay,control=timed(lambda:counterfactual(m,nets,*view,AT,p,beta,Intervention(table=main["first"])))
    assert same_motion(main,replay) and torch.equal(main["first"],replay["first"])
    del replay
    # The reimplementation must agree with the parent even before intervening.
    import rollx
    mirror,mirror_t=timed(lambda:rollx._roll(m,nets,*view,AT,p,beta,False,Intervention(),256))
    for key in ("x","v","first","cum"):
        assert torch.equal(mirror[key],main[key]),key
    del mirror
    frozen=schedules(main["first"],data["first"])
    assert torch.equal(frozen[7],data["first"])
    result=scene(m,main,data,p["scale"])
    assert result.shape[:2]==(64,4)
    changed={k:v.clone() for k,v in data.items()}
    for k in ("damage","x","v"):
        changed[k][:,AT+1:]=0.
    changed["first"][changed["first"]>AT]=AT+1
    new_view=user_inputs(changed,AT)
    assert all(torch.equal(a[k],b[k]) for a,b in zip(view,new_view) for k in a)
    future,extra=timed(lambda:ordinary(m,nets,new_view,p,beta))
    assert same_motion(main,future) and torch.equal(main["first"],future["first"])
    nll=calibration_curve(main,data)
    total=C.now()-start
    return dict(status="PASS",tag="cal",warm_steps=24,arm="D",seed=seed,
                batch16=reports,batch64=full,rate16=64/sum(v["seconds"] for v in reports),
                rate64=64/full["seconds"],batch_delta=float((main["x"]-small["x"]).abs().max()),
                time_differences=int((small["first"]!=main["first"]).sum()),
                replay=control,mirror=mirror_t,corrupt_future=extra,exact_replay=True,exact_mirror=True,
                blocked_future=True,nll=nll,setup_s=t-start,elapsed_s=total,unique_scenes=64)


def means(d,y):
    counts=pos_error(d,y,AT)
    assert counts[:,1].min()>0
    return (counts[:,0]/counts[:,1]).cpu().numpy()


@torch.no_grad()
def calibrate(arm,seed):
    configure()
    parent_check=C.utc_job("single","baseline",42)
    assert parent_check["status"]=="PASS" and parent_check["exact_replay"]
    t=C.now()
    m=C.Mesh()
    nets,cfg=restored(arm,seed)
    policy,beta=physical_settings(cfg)
    data=calibration_data()
    view=user_inputs(data,AT)
    base,base_time=timed(lambda:ordinary(m,nets,view,policy,None,False))
    raw=calibration_curve(base,data)
    assert abs(raw["at_two"]-cfg["calibration"]["losses"][-1])<1.e-7
    del base
    rec,rt=timed(lambda:ordinary(m,nets,view,policy,beta,False))
    ref=means(data,rec)
    rec_curve=calibration_curve(rec,data)
    del rec
    grid=[]
    curves={}
    for cut in GRID:
        p=dict(scale=2.,threshold=cut)
        y,perf=timed(lambda:ordinary(m,nets,view,p,beta))
        v=means(data,y)
        ratios=v/np.maximum(ref,1.e-12)
        score=float(ratios[[3,4,5]]@np.array([.2,.3,.5]))
        grid.append(dict(cut=cut,metrics=v.tolist(),ratios=ratios.tolist(),feasible=bool(ratios[0]<=1.02),
                         cost=score,perf=perf))
        curves[cut]=calibration_curve(y,data)
        del y
    valid=[z for z in grid if z["feasible"]]
    winner=min(valid,key=lambda z:(z["cost"],z["cut"]))["cut"] if valid else policy["threshold"]
    print("DECISION",arm,seed,policy["threshold"],winner,curves[winner]["chosen"],flush=True)
    return dict(arm=arm,seed=seed,n=64,data="cal",truth_inputs=False,
                original=policy,policy=dict(scale=2.,threshold=winner),score_scale=curves[winner]["chosen"],
                original_score_scale=curves[policy["threshold"]]["chosen"],no_release=raw,record=rec_curve,
                write=curves[policy["threshold"]],decision=curves[winner],record_pos=ref.tolist(),
                baseline_times=[base_time,rt],grid=grid,elapsed_s=C.now()-t)


def save_study(arm,seed,rows):
    out=C.S/f"stats/diagnose{arm}_{seed}.npz"
    with out.open("xb") as f:
        np.savez_compressed(f,**{k:np.concatenate(v,0) for k,v in rows.items()})
    return C.digest(out)


@torch.no_grad()
def diagnose(arm,seed):
    from lockx import check
    lock=check()
    configure()
    start=C.now()
    mesh=C.Mesh()
    nets,cfg=restored(arm,seed)
    p,beta=physical_settings(cfg)
    cal=C.utc_job("decisions","calibrate"+arm,seed)
    rows={}
    receipts=[]
    def add(k,v):
        rows.setdefault(k,[]).append(v)
    for batch in range(4):
        t0=C.now()
        d=load_dev(batch)
        view=user_inputs(d,AT)
        add("valid",truth(d)[1].cpu().numpy())
        add("mode",d["mode"].cpu().numpy())
        t1=C.now()
        timings={}
        def run(name,fn,scale=None):
            y,perf=timed(fn)
            q=C.now()
            add(name,scene(mesh,y,d,scale))
            perf["score_s"]=C.now()-q
            timings[name]=perf
            return y
        run("record",lambda:ordinary(mesh,nets,view,p,beta,False),2.)
        y=run("write",lambda:ordinary(mesh,nets,view,p,beta),2.)
        add("probability",scene(mesh,y,d,cal["original_score_scale"]))
        run("damage",lambda:propagate_damage(mesh,nets,*view,AT,p,beta),2.)
        if p==cal["policy"]:
            changed=y
        else:
            changed=run("decision",lambda:ordinary(mesh,nets,view,cal["policy"],beta),2.)
        if changed is y:
            add("decision",rows["write"][-1])
        add("dual",scene(mesh,changed,d,cal["score_scale"]))
        del changed
        # None of the potential outcomes below can be used in an ordinary forward.
        cut=C.now()
        interventions=schedules(y["first"],d["first"])
        z=load_dev(batch,truth=True)
        setup=C.now()-cut
        for bits,table in interventions.items():
            name="median" if bits==8 else "switch"+str(bits)
            replay=run(name,lambda:counterfactual(mesh,nets,*view,AT,p,beta,Intervention(table=table)))
            assert torch.equal(replay["first"],table)
            if bits==0:
                assert same_motion(replay,y)
            del replay
        del y
        run("known_k",lambda:counterfactual(mesh,nets,*view,AT,p,beta,Intervention(stiffness=z["k"])),2.)
        run("known_c",lambda:counterfactual(mesh,nets,*view,AT,p,beta,Intervention(critical=z["crit"])))
        # No neural parameters are used in these last two paths. Execute just once.
        if arm=="D" and seed==42:
            run("known_both",lambda:material_roll(mesh,*view,AT,z["k"],z["crit"]))
            run("known_full",lambda:material_roll(mesh,*view,AT,z["k"],z["crit"],exact_v=d["v"][:,AT]))
            for origin in (C.EARLY,C.LATE):
                passed=user_inputs(d,origin)[0]
                add("hint"+str(origin),prefix_evidence(mesh,passed,z["crit"],d["first"],origin))
        receipts.append(dict(batch=batch,offset=batch*64,n=64,prepare_s=t1-t0,oracle_open_s=setup,
                             replay_exact=True,branches=timings,elapsed_s=C.now()-t0))
        del d,z,view
        print("BATCH",arm,seed,batch,round(receipts[-1]["elapsed_s"],2),flush=True)
    assert all(sum(len(x) for x in v)==256 for v in rows.values())
    sha=save_study(arm,seed,rows)
    return dict(arm=arm,seed=seed,weights=cfg["fit_hash"],n=256,primary=p,decision=cal["policy"],
                panel=lock["panel"],stats_sha=sha,groups=receipts,elapsed_s=C.now()-start)
