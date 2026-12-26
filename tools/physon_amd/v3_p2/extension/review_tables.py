"""Independent, paired-by-geometry bootstrap. Oracle curves report full-panel optima only."""
import csv
import json
import time

import numpy as np
from common import W,SEEDS,H,digest,read_json,save_json
from independent import GROUPS,ARMS,LABELS,METHODS,N
from downstream import E

OUT=W/"records/analysis"
RNG=2026122608
BOOT=10000


def dump(name,entries):
    with (OUT/f"{name}.csv").open("w",encoding="utf8",newline="") as f:
        c=csv.DictWriter(f,fieldnames=entries[0].keys(),lineterminator="\n")
        c.writeheader()
        c.writerows(entries)


def job(seed,name):
    phase="review-first" if seed==42 else "review-rest"
    return read_json(W/f"records/{phase}/{name}_{seed}.json")["result"]


def ci(d):
    return [float(d[0]),*map(float,np.quantile(d[1:],[.025,.975]))]


def f1nll(z):
    tp,fp,fn,n,loss=np.moveaxis(z,-1,0)
    return np.stack((2*tp/np.maximum(1,2*tp+fp+fn),loss/n),-1)


def flatten(d):
    return tuple(ci(d[:,k]) for k in range(2))


def contrast(z,s,y,group,tag,k):
    i,j=s
    a,b=y
    m=z[:,i,k,j]-z[:,a,k,b]
    f,n=flatten(m)
    return dict(group=group,budget=LABELS[k],comparison=tag,f1=f[0],f1_lo=f[1],f1_hi=f[2],
                nll=n[0],nll_lo=n[1],nll_hi=n[2])


def main():
    now=time.perf_counter()
    OUT.mkdir(exist_ok=False)
    files=[]
    for seed in SEEDS:
        f=E/"stats"/f"trial_{seed}.npz"
        assert digest(f)==job(seed,"trial")["stats_sha"]
        with np.load(f,allow_pickle=False) as z:
            files.append(dict(z))
    w=np.zeros((BOOT+1,N))
    draw=np.random.default_rng(RNG).integers(0,N,(BOOT,N))
    np.add.at(w,(1+np.arange(BOOT)[:,None],draw),1.)
    w[0]=1.
    rows=[]
    differences=[]
    gap=[]
    dy=[]
    per_seed=[]
    dyn_seed=[]
    stress=[]
    reference=None
    for group in GROUPS:
        a=np.stack([f[group+"_a"] for f in files]).astype(np.float64)
        b=np.stack([f[group+"_b"] for f in files])
        assert a.shape==(5,5,N,4,2) and b.shape==(5,2,N,5,7,5)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        dyn=(w@a.mean(0).transpose(1,0,2,3).reshape(N,-1)/N).reshape(len(w),5,4,2)
        for ai,arm in enumerate(ARMS):
            for hi,h in enumerate(H):
                vals=dyn[:,ai,hi]
                dd=vals-dyn[:,ARMS.index("A1"),hi]
                p,v=flatten(dd)
                dy.append(dict(group=group,arm=arm,step=h,position=vals[0,0],com=vals[0,1],
                       dx=p[0],dx_lo=p[1],dx_hi=p[2],dv=v[0],dv_lo=v[1],dv_hi=v[2]))
                for si,s in enumerate(SEEDS):
                    dyn_seed.append(dict(group=group,arm=arm,step=h,seed=s,
                                    position=a[si,ai,:,hi,0].mean(),com=a[si,ai,:,hi,1].mean()))
        z=np.zeros((len(w),2,5,7,2))
        for sj,s in enumerate(SEEDS):
            sc=b[sj].transpose(1,0,2,3,4).reshape(N,-1)
            v=f1nll((w@sc).reshape(len(w),2,5,7,5))
            z+=v/5
            assert np.allclose(v[0,0,-1],v[0,1,-1])
            for bi,name in enumerate(("lr","tiny")):
                assert (v[0,bi,:,6:7,0]>=v[0,bi,:,:,0]-1e-8).all()
                assert (v[0,bi,:,5:6,1]<=v[0,bi,:,:,1]+1e-8).all()
                for k,l in enumerate(LABELS):
                    for j,choice in enumerate(METHODS):
                        per_seed.append(dict(group=group,branch=name,budget=l,method=choice,seed=s,
                                             f1=v[0,bi,k,j,0],nll=v[0,bi,k,j,1]))
        for k,l in enumerate(LABELS):
            for bi,name in enumerate(("lr","tiny")):
                for j,choice in enumerate(METHODS):
                    f,n=flatten(z[:,bi,k,j])
                    # Re-solving a global fractional oracle inside every bootstrap is not the estimand.
                    rows.append(dict(group=group,branch=name,budget=l,method=choice,
                        f1=f[0],f1_lo=f[1] if j<5 else "",f1_hi=f[2] if j<5 else "",
                        nll=n[0],nll_lo=n[1] if j<5 else "",nll_hi=n[2] if j<5 else ""))
            if k in (1,2,3):
                for label,left,right in [
                    ("lr_original_vs_random",(0,0),(0,2)),("lr_original_vs_strain",(0,0),(0,3)),
                    ("lr_original_vs_active",(0,0),(0,4)),("switch_base_only",(1,0),(0,0)),
                    ("refit_policy_only",(1,1),(1,0)),("both_vs_original",(1,1),(0,0)),
                    ("tiny_matched_vs_random",(1,1),(1,2)),("tiny_matched_vs_strain",(1,1),(1,3)),
                    ("tiny_matched_vs_active",(1,1),(1,4))]:
                    differences.append(contrast(z,left,right,group,label,k))
                for bi,name,j in [(0,"lr",0),(1,"tiny",1)]:
                    cand=z[:,bi,k,j]
                    delta=cand-z[:,bi,0,j]
                    f,n=flatten(delta)
                    differences.append(dict(group=group,budget=l,comparison=name+"_vs_no_refinement",
                        f1=f[0],f1_lo=f[1],f1_hi=f[2],nll=n[0],nll_lo=n[1],nll_hi=n[2]))
                    full=z[0,bi,-1,j,0]
                    optimum=z[0,bi,k,6,0]
                    gap.append(dict(group=group,budget=l,branch=name,actual=cand[0,0],
                        oracle_f1=optimum,all_fine=full,selection_gap=optimum-cand[0,0],
                        remaining_at_best=full-optimum,total_gap=full-cand[0,0]))
        if reference is None:
            reference=z
            a_ref=dyn
        else:
            for bi,name,j in [(0,"lr",0),(1,"tiny",1)]:
                for k,l in enumerate(LABELS):
                    f,n=flatten(z[:,bi,k,j]-reference[:,bi,k,j])
                    stress.append(dict(branch=name,budget=l,f1=f[0],f1_lo=f[1],f1_hi=f[2],
                                       nll=n[0],nll_lo=n[1],nll_hi=n[2]))
            paired_dyn={str(h):ci(dyn[:,2,hi,0]-a_ref[:,2,hi,0]) for hi,h in enumerate(H)}
    for name,table in (("routing",rows),("paired",differences),("gaps",gap),("dynamics",dy),
                       ("per_seed",per_seed),("trajectory_seeds",dyn_seed),("material_shift",stress)):
        dump(name,table)
    timing=[]
    for seed in SEEDS:
        run=job(seed,"latency")
        full=next(r["wall_s"] for r in run["rows"] if r["branch"]=="full")
        for row in run["rows"]:
            match=next(x for x in per_seed if x["group"]=="nominal" and x["seed"]==seed and x["budget"]==row["budget"] and
                       x["method"]==("matched" if row["branch"]=="tiny" else "original") and x["branch"]==("tiny" if row["branch"]=="tiny" else "lr"))
            timing.append(dict(seed=seed,branch=row["branch"],budget=row["budget"],calls=row["calls"],wall_s=row["wall_s"],
                         speedup=full/row["wall_s"],p95_ms=row["p95_ms"],origins_per_s=row["origins_per_s"],
                         f1=row["f1"],nll=row["nll"],df1=row["f1"]-match["f1"],dnll=row["nll"]-match["nll"],
                         coarse_and_cheap_ms=row["stage_ms"][0],rank_ms=row["stage_ms"][1],selected_ms=row["stage_ms"][2]))
    dump("timing",timing)
    assert len(timing)==45 and len(rows)==140
    result=dict(bootstrap=BOOT,bootstrap_seed=RNG,independent_units=N,paired_rollouts=N*2,
             train_seeds=list(SEEDS),paired_AP_position_change=paired_dyn,
             max_stream_f1_diff=max(abs(r["df1"]) for r in timing),max_stream_nll_diff=max(abs(r["dnll"]) for r in timing),
             elapsed_s=time.perf_counter()-now,primary_verdict_unchanged=True,astra_calls=0)
    save_json(OUT/"summary.json",result)
    print(result)
    for row in gap:
        print(row)
    for row in differences:
        if row["budget"]=="20":
            print(row)


if __name__=="__main__":
    main()
