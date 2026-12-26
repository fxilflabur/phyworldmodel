"""Post-lock, whole-family paired statistics and pre-specified promotion decision. No fitting."""
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

import numpy as np

from common import W,S,H,SEEDS,digest,pack,read_json,save_json
from freeze31 import check_lock,clean,record,BASE
from eval31 import METRICS,CONTROLS
from model31 import TEST_TIMES

R=W/"records"
OUT=R/"tables"
N=256
NBOOT=10000
BOOT_SEED=2026122620
LOADS=("X","Y","biaxial","oblique")


def table(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bootstrap():
    order=np.random.default_rng(BOOT_SEED).integers(0,N,size=(NBOOT,N))
    w=np.zeros((NBOOT+1,N),dtype=np.float64)
    w[0]=1
    np.add.at(w,(1+np.arange(NBOOT)[:,None],order),1.)
    return w/N


def interval(series):
    lo,hi=np.quantile(series[1:],[.025,.975])
    return dict(mean=float(series[0]),lo=float(lo),hi=float(hi))


def get_job(arm,seed):
    return record("now" if arm=="Tnow" else "fit","fit"+arm,seed)


def fit_summary(arms):
    history=[]
    summary=[]
    budgets=[]
    for arm in arms:
        runs=[get_job(arm,s) for s in SEEDS]
        for seed,v in zip(SEEDS,runs):
            summary.append(dict(arm=arm,seed=seed,trained=v["trained"],selected_epoch=v["selected_epoch"],
              dev16=v["dev"][-1],params=v.get("params",130195),updates=v.get("updates",0),
              batch=v.get("batch",""),micro=v.get("config",{}).get("micro",""),rate=v.get("rate",""),
              prep_s=v.get("prep_s",""),train_s=v.get("train_s",""),dev_s=v.get("dev_s",""),wall_s=v["wall_s"]))
            for c in v.get("validation",[]):
                history.append(dict(arm=arm,seed=seed,epoch=c["epoch"],train_s=c["train_s"],elapsed_s=c["elapsed_s"],
                              train_loss=v["trace"][c["epoch"]-1][0],dev16=c["dev"][-1]))
        for budget in [10,30,60,120,240,480,960,1200]:
            eligible=[]
            for v in runs:
                if arm=="AP":
                    eligible.append(v["dev"][-1])
                else:
                    values=[x["dev"][-1] for x in v["validation"] if x["train_s"]<=budget]
                    if values:
                        eligible.append(min(values))
            budgets.append(dict(arm=arm,train_seconds=budget,n_available=len(eligible),
                           n_finished=sum(v.get("train_s",0.)<=budget for v in runs),
                           dev16=mean(eligible) if len(eligible)==5 else ""))
    table("fits",summary)
    table("training_curve",history)
    table("time_budget",budgets)


def predictions(arms):
    files={}
    checks={}
    for arm in arms:
        seeds=[]
        for s in SEEDS:
            report=record("score","score"+arm,s)
            path=S/f"stats/{arm}_{s}.npz"
            assert report["panel_sha"]==digest(R/"panel.json")
            assert report["metrics_sha"]==digest(path)
            assert report["origins"]==1280 and not report["nonfinite"]
            with np.load(path,allow_pickle=False) as source:
                values={key:v.astype(np.float64) for key,v in source.items()}
            assert all(np.isfinite(a).all() for a in values.values())
            assert values["normal"].shape==(256,5,16,3)
            assert values["held"].shape==(256,16,3)
            assert np.allclose(values["normal"].mean((0,1)),report["mean"],atol=1e-11)
            seeds.append(values)
        for k in seeds[0]:
            files.setdefault(k,{})[arm]=np.stack([s[k] for s in seeds])
    return files


def trajectories(all_files,w,arms,best,raw):
    z=all_files["normal"]
    # A row is a single independent family after pooling all 5 origins; no targets or raw positions leave SFS.
    clusters=[]
    main=[]
    seeded=[]
    paired=[]
    strata=[]
    worst=[]
    scores={}
    boot={}
    for arm in arms:
        x=z[arm]
        sc=x.mean(2)
        scores[arm]=sc
        boot[arm]=(w@sc.mean(0).reshape(N,-1)).reshape(len(w),16,3)
        for j,seed in enumerate(SEEDS):
            for idx in range(N):
                clusters.append(dict(arm=arm,seed=seed,family=idx,pos8=sc[j,idx,7,0],pos16=sc[j,idx,15,0],
                                     vel16=sc[j,idx,15,1],com16=sc[j,idx,15,2]))
        for n in range(16):
            for k,name in enumerate(METRICS):
                individuals=sc[:,:,n,k]
                seed_means=individuals.mean(1)
                p95=np.quantile(individuals,.95,axis=1)
                main.append(dict(arm=arm,h=n+1,metric=name,**interval(boot[arm][:,n,k]),
                                 p95=float(p95.mean()),sd=float(seed_means.std(ddof=1))))
                if n+1 not in H:
                    continue
                seeded.extend(dict(arm=arm,h=n+1,metric=name,seed=s,mean=m,p95=p)
                              for s,m,p in zip(SEEDS,seed_means,p95))
            if n+1 in H:
                avg=sc[:,:,n,0].mean(0)
                ix=int(avg.argmax())
                worst.append(dict(arm=arm,h=n+1,family=ix,loading=LOADS[raw["mode"][ix]],pos=avg[ix]))
                horizon=n+1
                new=raw["new"]
                prev=np.stack([new[:,:t+1].sum(1)>0 for t in TEST_TIMES],1)
                after=np.stack([new[:,t+1:t+horizon+1].sum(1)>0 for t in TEST_TIMES],1)
                masks=[("any_new",after),("no_new",~after),("onset",~prev&after),
                       ("continued",prev&after),("quiet_after",prev&~after),("never_yet",~prev&~after)]
                for idx,load in enumerate(LOADS):
                    masks.append((load,np.broadcast_to((raw["mode"]==idx)[:,None],after.shape)))
                for lab,mask in masks:
                    v=x.mean(0)[:,:,n,0][mask]
                    strata.append(dict(arm=arm,h=horizon,stratum=lab,origins=len(v),families=int(mask.any(1).sum()),
                                       pos=float(v.mean()) if len(v) else ""))
    comparisons=[("T",best),("F","AP"),("R","F"),("D","R"),("G","R"),("G","D"),
                 ("T","G"),("T","D"),("T","R"),("T","F"),("T","AP"),(best,"AP")]
    if "Tnow" in arms:
        comparisons.append(("T","Tnow"))
    for left,right in dict.fromkeys(comparisons):
        if left==right:
            continue
        diff=boot[left]-boot[right]
        a,b=scores[left],scores[right]
        for h in H:
            for k,name in enumerate(METRICS):
                den=boot[right][0,h-1,k]
                paired.append(dict(left=left,right=right,h=h,metric=name,
                    **interval(diff[:,h-1,k]),reduction=float(-diff[0,h-1,k]/den),
                    n_lower=int(((a-b)[:,:,h-1,k].mean(1)<0).sum()),
                    better_scenes=int(((a-b)[:,:,h-1,k].mean(0)<0).sum())))
    table("rollout",main)
    table("per_seed",seeded)
    table("paired",paired)
    table("strata",strata)
    table("worst",worst)
    table("family_errors",clusters)
    return main,paired


def probes(files,w,arms):
    order=[]
    action=[]
    for arm in arms:
        normal=files["normal"][arm]
        for j,name in enumerate(CONTROLS):
            branch=files[name][arm]
            for h in H:
                delta=branch[:,:,:,h-1,0]-normal[:,:,:,h-1,0]
                by_scene=delta.mean((0,2))
                output_change=files["output_shift"][arm][:,:,:,h-1,j]
                order.append(dict(arm=arm,intervention=name,h=h,**interval(w@by_scene),
                          changed_pos_mean=float(output_change.mean()),changed_pos_max=float(output_change.max()),
                          n_degraded=int((delta.mean((1,2))>0).sum())))
                if arm in ("AP","F","R","Tnow"):
                    assert np.max(np.abs(delta))==np.max(np.abs(output_change))==0.
        for h in H:
            val=files["control_effect"][arm][:,:,h-1].mean(0)
            stop=files["held"][arm][:,:,h-1,0].mean(0)
            action.append(dict(arm=arm,h=h,continued_error=float(normal[:,:,0,h-1,0].mean()),
                  hold_error=float(stop.mean()),response_pred=float(val[:,0].mean()),
                  response_true=float(val[:,1].mean()),relative_effect_error=float(val[:,2].mean()/val[:,1].mean()),
                  **interval(w@val[:,2])))
    table("history",order)
    table("action",action)


def costs(arms,best):
    rows=[]
    for seed in SEEDS:
        report=record("cost","cost",seed)
        assert len(report["times"])==4*len(arms)
        for r in report["times"]:
            rows.append({k:v for k,v in r.items() if k not in ("cuda_ms","host_ms")})
    def vector(arm,mode,batch,metric):
        subset={v["seed"]:v[metric] for v in rows if (v["arm"],v["mode"],v["batch"])==(arm,mode,batch)}
        return np.asarray([subset[s] for s in SEEDS])
    report=[]
    for mode in ("graph","eager"):
        for b in (1,32):
            for a in arms:
                def v(metric):
                    return vector(a,mode,b,metric)
                assert v("parity").max()<1e-5
                report.append(dict(mode=mode,batch=b,arm=a,p50_ms=median(v("p50_ms")),p95_ms=median(v("p95_ms")),
                    cuda_p50_ms=median(v("cuda_p50_ms")),peak_alloc_mib=median(v("peak_alloc_mib")),
                    total_peak_mib=median(v("total_peak_mib")),windows_per_s=median(v("effective_per_s")),
                    latency_ratio=median(v("p50_ms")/vector(best,mode,b,"p50_ms")),
                    memory_ratio=median(v("peak_alloc_mib")/vector(best,mode,b,"peak_alloc_mib"))))
    table("timing",report)
    table("timing_seeds",rows)
    return report


def decision(lock,main,paired,cost):
    best=lock["competitor"]
    policy=lock["gates"]
    def get(a,h,name):
        return next(r for r in main if (r["arm"],r["h"],r["metric"])==(a,h,name))
    def ratio(h,name,field="mean"):
        return float(get("T",h,name)[field]/get(best,h,name)[field])
    p=next(r for r in paired if (r["left"],r["right"],r["h"],r["metric"])==("T",best,16,"pos"))
    t=next(r for r in cost if r["mode"]=="graph" and r["batch"]==32 and r["arm"]=="T")
    m=dict(h16_reduction=p["reduction"],h16_mean_difference=p["mean"],h16_ci=[p["lo"],p["hi"]],
           wins=p["n_lower"],better_scenes=p["better_scenes"],h8_ratio=ratio(8,"pos"),
           velocity_ratio=ratio(16,"vel"),p95_ratio=ratio(16,"pos","p95"),com16=get("T",16,"com")["mean"],
           latency_ratio=float(t["latency_ratio"]),memory_ratio=float(t["memory_ratio"]),nonfinite=0)
    tests=dict(min_gain=m["h16_reduction"]>=policy["minimum_relative_reduction"],
          ci=m["h16_ci"][1]<policy["upper_95_percent_limit_of_paired_delta_below"],
          winning_seeds=m["wins"]>=policy["minimum_winning_seeds"],
          pos8=m["h8_ratio"]<=1+policy["max_h8_relative_increase"],
          vel16=m["velocity_ratio"]<=1+policy["max_h16_velocity_relative_increase"],
          p95=m["p95_ratio"]<=1+policy["max_h16_p95_relative_increase"],
          com=m["com16"]<=policy["max_center_velocity_absolute"],
          finite=m["nonfinite"]<=policy["maximum_nonfinite_rollouts"],
          latency=m["latency_ratio"]<=policy["max_batch32_latency_ratio"],
          memory=m["memory_ratio"]<=policy["max_batch32_memory_ratio"])
    science=all(v for k,v in tests.items() if k not in ("latency","memory"))
    verdict="PROMOTE_T" if all(tests.values()) else ("T_RESEARCH_ONLY" if science else "KEEP_NON_T")
    return dict(metrics=m,passed=tests,verdict=verdict,competitor=best,
           selected="T" if all(tests.values()) else best,scientific_pass=science)


def main():
    t0=time.perf_counter()
    lock=check_lock()
    for phase in ("score","cost"):
        clean(phase)
    arms=lock["arms"]
    best=lock["competitor"]
    OUT.mkdir(exist_ok=False)
    raw={k:v.numpy() for k,v in pack(S/"data/blind.pt").items() if k in ("mode","new")}
    files=predictions(arms)
    w=bootstrap()
    fit_summary(arms)
    points,paired=trajectories(files,w,arms,best,raw)
    probes(files,w,arms)
    cost=costs(arms,best)
    result=decision(lock,points,paired,cost)
    result.update(at=datetime.now(timezone.utc).isoformat(),run=W.name,arms=arms,seeds=SEEDS,origins=TEST_TIMES,
             resamples=NBOOT,bootstrap_seed=BOOT_SEED,families=N,astra_calls=0,stage30="PASS",stage31="COMPLETE",
             panel_sha=digest(R/"panel.json"),model_lock_sha=digest(R/"lock.json"),wall_s=time.perf_counter()-t0)
    save_json(OUT/"summary.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
