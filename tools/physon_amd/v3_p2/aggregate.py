"""Scene-paired bootstrap for P2. Reads sealed aggregates. No fitting or model invocation."""
import csv
import json
import math
import time
from pathlib import Path
import numpy as np

from common import W,S,H,SEEDS,LABELS,POLICIES,RATES,read_json,save_json,pack,digest

DEST=W/"records"/"analysis"
N=10000
BOOT=20261226
CONTROLS=("random","strain_abs","strain_active")
MODES=("uniaxial_x","uniaxial_y","biaxial","oblique")


def csv_file(name,rows):
    with (DEST/name).open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def job(seed,name):
    phase="test-first" if seed==42 else "test-rest"
    return read_json(W/f"records/{phase}/{name}_{seed}.json")["result"]


def load(k):
    stack=[]
    for seed in SEEDS:
        f=S/"stats"/f"{k}_{seed}.npz"
        assert job(seed,"evaluate")["digests"][k]==digest(f)
        with np.load(f) as z:
            stack.append({a:v.astype(np.float64) for a,v in z.items()})
    return {a:np.stack([z[a] for z in stack]) for a in stack[0]}


def samples():
    draw=np.random.default_rng(BOOT).integers(0,154,(N,154))
    w=np.zeros((N+1,154),dtype=np.float64)
    w[0]=1
    np.add.at(w,(1+np.arange(N)[:,None],draw),1.)
    return w


def conf(arr):
    lo,hi=np.quantile(arr[1:],(.025,.975))
    return dict(mean=float(arr[0]),lo=float(lo),hi=float(hi))


def motion_suite(name,arrays,metrics,pairs,w,modes):
    rows=[]
    delta=[]
    strata=[]
    seed_rows=[]
    worst=[]
    summary={}
    for key,data in arrays.items():
        assert data.shape==(5,154,8,4,len(metrics)) and np.isfinite(data).all()
        sc=data.mean(2)
        # For a linear metric, the average over seeds commutes with resampling scenes.
        boot=(w@sc.mean(0).reshape(154,-1)/154.).reshape(len(w),4,len(metrics))
        summary[key]=(boot,sc.mean(1))
        for j,h in enumerate(H):
            for k,metric in enumerate(metrics):
                tags=dict(model=key,step=h,metric=metric)
                vals=sc[:,:,j,k].mean(1)
                rows.append(dict(**tags,**conf(boot[:,j,k]),seed_sd=vals.std()))
                seed_rows.extend([dict(**tags,seed=s,value=v) for s,v in zip(SEEDS,vals)])
                means=sc[:,:,j,k].mean(0)
                ix=int(means.argmax())
                worst.append(dict(**tags,scene=870+ix,mode=MODES[modes[ix]],value=means[ix]))
                for mode,label in enumerate(MODES):
                    subset=means[modes==mode]
                    strata.append(dict(**tags,mode=label,scenes=len(subset),mean=subset.mean()))
    for a,b in pairs:
        diff=summary[a][0]-summary[b][0]
        ds=summary[a][1]-summary[b][1]
        for j,h in enumerate(H):
            for k,metric in enumerate(metrics):
                delta.append(dict(left=a,right=b,step=h,metric=metric,**conf(diff[:,j,k]),lower_seeds=int((ds[:,j,k]<0).sum())))
    for suffix,table in [("",rows),("_paired",delta),("_seeds",seed_rows),("_modes",strata),("_worst",worst)]:
        csv_file(name+suffix+".csv",table)
    return rows,delta


def score(curve):
    # Last dimension TP, FP, FN, all active, NLL sum.
    tp,fp,fn,n,loss=np.moveaxis(curve,-1,0)
    return np.stack([loss/n,2*tp/np.maximum(1.,2*tp+fp+fn),tp/np.maximum(1.,tp+fp),tp/np.maximum(1.,tp+fn)],-1)


def routing(data,w,modes):
    assert data.shape==(5,154,8,len(RATES),len(POLICIES),5)
    sc=data.sum(axis=2)
    assert np.isfinite(sc).all() and np.allclose(sc.sum(axis=1)[...,3],3481234)
    seed_stats=score(sc.sum(axis=1))
    # Compute F1 within each seed, average over the same resampled scenes across all seeds.
    res=np.zeros((N+1,len(RATES),len(POLICIES),4),dtype=np.float64)
    for s in sc:
        pulled=(w@s.reshape(154,-1)).reshape(len(w),len(RATES),len(POLICIES),5)
        res+=score(pulled)/len(sc)
    assert np.allclose(res[0],seed_stats.mean(0))
    idx={p:POLICIES.index(p) for p in POLICIES}
    oracle=idx["oracle"]
    assert np.all(res[0,:,:,0]>=res[0,:,oracle:oracle+1,0]-1.e-8)
    for k in (0,-1):
        assert np.allclose(res[0,k],res[0,k,0])
    rows=[]
    deltas=[]
    cases=[]
    by_mode=[]
    single=[]
    metric_names=("nll","f1","precision","recall")
    for j,(rate,label) in enumerate(zip(RATES,LABELS)):
        for m,name in enumerate(POLICIES):
            point=res[0,j,m]
            total=round(154*8*36*rate)
            tags=dict(budget=label,policy=name)
            row=dict(**tags,patches=total,fraction=total/(154*8*36))
            for h,metric in enumerate(metric_names):
                value=conf(res[:,j,m,h])
                row.update({metric:value["mean"],metric+"_lo":value["lo"],metric+"_hi":value["hi"]})
            gap=res[0,0,0,0]-res[0,j,oracle,0]
            row["fraction_oracle_gain"]=(res[0,0,0,0]-point[0])/gap if gap>1e-12 else ""
            row["fraction_full_gain"]=(res[0,0,0,0]-point[0])/(res[0,0,0,0]-res[0,-1,0,0])
            rows.append(row)
            for k,seed in enumerate(SEEDS):
                single.append(dict(**tags,seed=seed,**dict(zip(metric_names,seed_stats[k,j,m]))))
            for mid,mode_name in enumerate(MODES):
                z=score(sc[:,modes==mid,j,m,:].sum(1)).mean(0)
                by_mode.append(dict(**tags,mode=mode_name,scenes=int((modes==mid).sum()),**dict(zip(metric_names,z))))
            if m==idx["learned"]:
                continue
            d=res[:,j,idx["learned"]]-res[:,j,m]
            ds=seed_stats[:,j,idx["learned"]]-seed_stats[:,j,m]
            cn,cf=conf(d[:,0]),conf(d[:,1])
            both=int(((ds[:,0]<0)&(ds[:,1]>0)).sum())
            passed=bool(cn["hi"]<0. and cf["lo"]>0. and both>=4)
            required=label in ("20","33","50") and name in CONTROLS
            deltas.append(dict(budget=label,vs=name,required=int(required),nll=cn["mean"],nll_lo=cn["lo"],nll_hi=cn["hi"],
                f1=cf["mean"],f1_lo=cf["lo"],f1_hi=cf["hi"],joint_wins=both,passed=int(passed)))
            if required:
                local=score(sc[:,:,j,0,:]).mean(0)-score(sc[:,:,j,m,:]).mean(0)
                i=int(local[:,0].argmax())
                f=int(local[:,1].argmin())
                cases.append(dict(budget=label,vs=name,largest_excess_nll=local[i,0],nll_scene=i+870,
                                  worst_f1_delta=local[f,1],f1_scene=f+870,nll_wins=int((local[:,0]<0).sum()),
                                  f1_wins=int((local[:,1]>0).sum())))
    for suffix,table in [("",rows),("_paired",deltas),("_seeds",single),("_modes",by_mode),("_worst",cases)]:
        csv_file("selection"+suffix+".csv",table)
    return rows,deltas

def speed(rows):
    ms=[]
    timing=[]
    for j,label in enumerate(LABELS):
        bb=[]
        learned=next(r for r in rows if r["budget"]==label and r["policy"]=="learned")
        for seed in SEEDS:
            score_card=job(seed,"measure")
            t=score_card["times"][str(j)]
            full=score_card["times"]["6"]
            assert t["calls"]==job(seed,"evaluate")["calls_per_budget"][j]==learned["patches"]
            c,route,prepare,refine=t["stage_ms"]
            bb.append(dict(budget=label,seed=seed,n=t["n"],patches=t["calls"],seconds=t["wall_s"],
                           relative=full["wall_s"]/t["wall_s"],origins_per_s=t["examples_per_s"],
                           coarse_and_base_ms=c,rank_ms=route,patch_ms=prepare,refine_ms=refine,
                           peak_MiB=t["peak_MiB"],f1=t["f1"],nll=t["nll"],mask_diff=t["subset_disagreements"],
                           prob_mae=score_card["parity"]["prob_mae"],max_delta=score_card["parity"]["prob_max"]))
        ms.extend(bb)
        def col(k):
            return np.array([x[k] for x in bb])
        timing.append(dict(budget=label,patches=learned["patches"],fraction=learned["fraction"],
             median_seconds=np.median(col("seconds")),median_ratio=np.median(col("relative")),
             min_ratio=col("relative").min(),max_ratio=col("relative").max(),origins_per_s=np.median(col("origins_per_s")),
             peak_MiB=col("peak_MiB").max(),f1=col("f1").mean(),nll=col("nll").mean(),
             delta_f1=col("f1").mean()-learned["f1"],delta_nll=col("nll").mean()-learned["nll"],
             mask_diff=col("mask_diff").sum()))
    csv_file("timing.csv",timing)
    csv_file("timing_seeds.csv",ms)
    return timing


def main():
    start=time.perf_counter()
    DEST.mkdir(exist_ok=False)
    w=samples()
    modes=pack(S/"data/coarse.pt")["mode"][870:].numpy()
    data=load("dynamics")
    motion=load("motion")
    curves=load("allocation")["curves"]
    pos,dp=motion_suite("dynamics",data,("position","com_velocity"),
           [("AP","A1"),("AP","AM"),("AM_P","AM"),("AM","A1"),("AP","servo")],w,modes)
    local,dl=motion_suite("motion",motion,("node","macro","mismatch"),
           [("context","local"),("soft","context"),("coupled","soft"),("coupled","constant"),
            ("coupled","local"),("coupled","context")],w,modes)
    rows,diff=routing(curves,w,modes)
    timing=speed(rows)
    fine=[]
    for seed in SEEDS:
        for k,d in job(seed,"evaluate")["fine"].items():
            fine.append(dict(arm=k,seed=seed,**d))
    csv_file("fracture.csv",fine)
    required=[d for d in diff if d["required"]]
    assert len(required)==9
    def existing(model,step,metric):
        return next(float(d["mean"]) for d in pos if d["model"]==model and d["step"]==step and d["metric"]==metric)
    gate_a=[d for d in dp if d["left"]=="AP" and d["right"]=="A1" and d["step"] in (8,16)]
    assert len(gate_a)==4
    violation=motion["coupled"][...,1]-motion["constant"][...,1]
    max_drift=float(np.abs(violation).max())
    tests=dict(position_and_momentum=all(float(z["hi"])<0 for z in gate_a),
               macro_consistency=max_drift<=1e-6,learned_selection=all(z["passed"] for z in required))
    a_ok=tests["position_and_momentum"] and tests["macro_consistency"]
    b_ok=tests["learned_selection"]
    failures=[dict(budget=d["budget"],vs=d["vs"]) for d in required if not d["passed"]]
    report=dict(protocol=digest(W/"protocol/PROTOCOL-v0.3-P2.md"),stage="P2",run=W.name,
                verdict="RELEASE_TO_P3" if a_ok and b_ok else "STOP",gates=tests,
                A_pass=a_ok,B_pass=b_ok,B_failures=failures,B_pass_count=sum(d["passed"] for d in required),
                max_macro_delta=max_drift,macro_prepost="mean over 36 candidate parent blocks per scene-time",
                max_mean_inconsistency=float(motion["coupled"][...,2].max()),
                position_reduction={str(k):1.-existing("AP",k,"position")/existing("A1",k,"position") for k in H},
                seeds=list(SEEDS),resamples=N,resample_seed=BOOT,unit="entire scene",n_scenes=len(modes),
                eval_origins=1232,full_patches=44352,per_seed_active=3481234,per_seed_positive=37645,
                sparse_nll_max_gap=float(max(abs(x["delta_nll"]) for x in timing)),
                sparse_f1_max_gap=float(max(abs(x["delta_f1"]) for x in timing)),
                elapsed_s=time.perf_counter()-start,astra_calls=0)
    save_json(DEST/"summary.json",report)
    print("P2",json.dumps(report),flush=True)
    for d in required:
        print(d,flush=True)
    for r in rows:
        if r["budget"] in ("20","33","50"):
            print(r["budget"],r["policy"],round(r["nll"],6),round(r["f1"],5),round(r["fraction_oracle_gain"],5))


if __name__=="__main__":
    main()
