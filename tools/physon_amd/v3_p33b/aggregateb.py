"""Pre-specified resource gates and matched low-budget comparisons. CPU aggregation only."""
from pathlib import Path
import json
import csv
from statistics import mean,median
import numpy as np
from gate32 import R,W,S,digest,read,success
from panelb import check
from dynamicsb import PATHS,QUOTAS
from measurex import HORIZONS,COLUMNS
from effects import weights
from aggregatex import combine,seed_mean
from aggregatez import resample

N=512
SEEDS=tuple(range(42,47))
OUT=R/"tables"
PRIMARY=(("risk256","A0"),("gain256","risk256"))
PAIRS=(("A0","record"),*[(p,"A0") for p in PATHS[2:]],
       ("gain256","risk256"),("gain256","reverse256"),("gain256","random256"),
       ("gain256","strain256"),("risk256","strain256"),("risk256","random256"),
       ("risk256","risk64"),("risk756","risk256"),("risk256","risk3026"),
       ("risk64","risk3026"),("risk756","risk3026"),("Fcal","F0"),("Fcal","Acal"))


def save(name,rows):
    with (OUT/(name+".csv")).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def prior_tables():
    learn=[]
    scans=[]
    for seed in SEEDS:
        fit=read(R/f"design/learn_{seed}.json")["result"]
        learn.append(dict(seed=seed,selected=fit["choice"],parameters=fit["parameters"],train_s=fit["train_s"],
                          n_fit=fit["train_n"],n_dev=fit["dev_n"],**fit["diagnostics"]))
        q=read(R/f"design/caps_{seed}.json")["result"]
        for name,grid in q["grid"].items():
            for row in grid:
                scans.append(dict(seed=seed,model=name,selected=row["cut"]==q["selected"][name]["threshold"],
                                  **{k:v for k,v in row.items() if k!="stats"}))
    save("benefit",learn)
    save("calibration",scans)


def inputs():
    arrays=[]
    logs=[]
    count=0
    for seed in SEEDS:
        sets=[]
        for base in (0,5,10):
            index=base+seed-42
            item=read(R/f"score/finalB_{index}.json")["result"]
            path=S/f"stats/finalB_{index}.npz"
            assert item["stats_sha"]==digest(path) and item["panel"]==digest(R/"holdout.json")
            assert item["seed"]==seed and item["offset"]==base//5*192
            with np.load(path,allow_pickle=False) as z:
                data={k:z[k] for k in z.files}
            assert set(data)=={"valid","mode",*PATHS}
            for name,other in item["reuse"].items():
                assert np.array_equal(data[name],data[other])
            sets.append(data)
            for g in item["groups"]:
                for name in PATHS:
                    key=item["reuse"].get(name,name)
                    x=g["paths"][key]
                    assert x["violations"]==0 and max(x["residual"])<=32*np.finfo(np.float32).eps
                    assert x["quota"]==QUOTAS.get(name,0)
                    if name==key:
                        count+=x["n"]
                    logs.append(dict(seed=seed,job=index,offset=g["offset"],path=name,executed=key,
                                     n=x["n"],seconds=x["seconds"],cuda_ms=x["cuda_ms"],peak=x["peak_mib"],
                                     reads=x["reads"],eligible=x["eligible"],score_s=x["score_s"],routes=x["routes"],
                                     force=x["residual"][0],torque=x["residual"][1],momentum=x["residual"][2]))
        arrays.append({k:np.concatenate([t[k] for t in sets]) for k in sets[0]})
    assert all(np.array_equal(z["valid"],arrays[0]["valid"]) and np.array_equal(z["mode"],arrays[0]["mode"]) for z in arrays)
    return {p:np.stack([z[p] for z in arrays]) for p in PATHS},arrays[0]["valid"],arrays[0]["mode"],logs,count


def speed(logs):
    perf=[]
    for key in PATHS:
        group=[z for z in logs if z["path"]==key]
        assert len(group)==45 and len({(z["seed"],z["offset"]) for z in group})==45
        den=sum(z["eligible"] for z in group)
        calls=sum(z["reads"] for z in group)
        dt=[z["seconds"] for z in group]
        perf.append(dict(path=key,quota=QUOTAS.get(key,0),batches=len(dt),reused=sum(z["path"]!=z["executed"] for z in group),
                         median=median(dt),p95=np.quantile(dt,.95),peak=max(z["peak"] for z in group),
                         per_second=64*len(dt)/sum(dt),mean_reads=calls/(64*180*len(dt)),share=calls/den if den else 0.))
    base=next(q for q in perf if q["path"]=="A0")
    for z in perf:
        z.update(time_ratio=z["median"]/base["median"],memory_ratio=z["peak"]/base["peak"])
    return perf


def comparisons(a,w,valid,j,h):
    work=[]
    for key in ("pos","vel","f1","cross_f1","nll","whole_pos","whole_vel","tail_pos"):
        if key in ("whole_pos","whole_vel","tail_pos") and h!="end":
            continue
        if h=="before" and key in ("f1","cross_f1"):
            continue
        ok=valid[:N,j]
        scores={p:resample(w,x[:,:N,j],ok,key) for p,x in a.items()}
        for left,right in PAIRS:
            lhs,rhs=scores[left],scores[right]
            delta=lhs-rhs
            lo,hi,lo975,hi975=np.quantile(delta[1:],[.025,.975,.0125,.9875])
            work.append(dict(h=h,left=left,right=right,metric=key,n=int(ok.sum()),estimate=lhs[0],
                             base=rhs[0],delta=delta[0],lo=lo,hi=hi,lo975=lo975,hi975=hi975,
                             relative=delta[0]/rhs[0] if rhs[0]!=0 else None,
                             primary=(left,right) in PRIMARY and h=="end" and key=="pos"))
    return work


def decisions(rows,pairs,perf):
    summary=[]
    for name in PATHS[2:]:
        def choose(h,k="pos",base="A0"):
            return next(v for v in pairs if v["left"]==name and v["right"]==base and v["h"]==h and v["metric"]==k)
        terminal=choose("end")
        mid=choose("after16")["relative"]
        velocity=choose("end","vel")["relative"]
        f1=choose("end","f1")["delta"]
        neg=next(q for q in rows if q["path"]==name and q["group"]=="low")["fp"]
        timer=next(z for z in perf if z["path"]==name)
        time_ratio=timer["time_ratio"]
        mem_ratio=timer["memory_ratio"]
        quality=bool(terminal["hi"]<0 and mid<=.02 and velocity<=.02 and f1>=-.01 and neg==0)
        cost=bool(time_ratio<=1.5 and mem_ratio<=2.)
        primary=bool((name=="risk256" and terminal["hi975"]<0) or
                     (name=="gain256" and choose("end",base="risk256")["hi975"]<0))
        summary.append(dict(path=name,relative_end=terminal["relative"],hi=terminal["hi"],cost16=mid,
                            cost_vel=velocity,f1_change=f1,low_fp=neg,time_ratio=time_ratio,memory_ratio=mem_ratio,
                            quality=quality,cost=cost,primary=primary,replace=(primary and quality and cost)))
    return summary


def main():
    lock=check()
    assert read(R/"holdout.json")["at"]<success("score",15)["registered"]
    a,valid,mode,logs,total=inputs()
    assert valid.shape==(576,4) and not valid[N:,:3].any() and valid[:,-1].all()
    assert np.bincount(mode[:N]).tolist()==[128]*4 and np.bincount(mode[N:]).tolist()==[16]*4
    w=np.concatenate([np.ones((1,N)),weights(n=N,rng=lock["rng"])])
    rows=[]
    details=[]
    families=[]
    pairs=[]
    strata=[]
    for j,h in enumerate(HORIZONS):
        for p,mat in a.items():
            assert mat.shape==(5,576,4,len(COLUMNS)) and np.isfinite(mat).all()
            for group,sl in (("test",slice(0,N)),("low",slice(N,None))):
                ok=valid[sl,j]
                if not ok.any():
                    continue
                batch=mat[:,sl,j][:,ok]
                seed_stats=[combine(one) for one in batch]
                tag=dict(path=p,h=h,group=group,n=int(ok.sum()))
                averaged=batch[:,:,0].mean(0)
                rows.append(dict(**tag,**seed_mean(seed_stats),p95=np.quantile(averaged,.95),worst=averaged.max()))
                for seed,metrics in zip(SEEDS,seed_stats):
                    details.append(dict(**tag,seed=seed,**metrics))
                if group=="test":
                    for m,label in enumerate(("X","Y","biaxial","oblique")):
                        sub=mat[:,:N,j][:,ok&(mode[:N]==m)]
                        strata.append(dict(path=p,h=h,loading=label,n=sub.shape[1],**seed_mean([combine(t) for t in sub])))
        for i in range(N):
            families.append(dict(h=h,family=i,mode=int(mode[i]),valid=int(valid[i,j]),
                                 **{p:mat[:,i,j,0].mean() for p,mat in a.items()}))
        pairs+=comparisons(a,w,valid,j,h)
    perf=speed(logs)
    gates=decisions(rows,pairs,perf)
    main_effects=[dict(**z,better=bool(z["hi975"]<0)) for z in pairs if z["primary"]]
    assert len(main_effects)==2
    report=dict(stage="P3.3B",seal=digest(R/"seal.json"),panel=digest(R/"holdout.json"),
                seeds=list(SEEDS),valid=valid[:N].sum(0).tolist(),n=N,low=64,trajectories=total,
                equivalent=len(PATHS)*576*len(SEEDS),substeps=180*total,bootstrap=10000,violations=0,
                max_residual={k:max(q[k] for q in logs) for k in ("force","torque","momentum")},
                primary=main_effects,replacements=[t["path"] for t in gates if t["replace"]],
                exploratory=[t["path"] for t in gates if t["quality"] and t["cost"] and not t["primary"]],
                astra_calls=0)
    OUT.mkdir()
    prior_tables()
    for name,data in (("metrics",rows),("seeds",details),("family_pos",families),("paired",pairs),
                      ("primary",main_effects),("decision",gates),("timing",logs),("performance",perf),("strata",strata)):
        save(name,data)
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print(report)


if __name__=="__main__":
    main()
