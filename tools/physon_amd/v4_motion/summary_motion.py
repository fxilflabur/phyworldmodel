"""Paired sensor-availability comparisons. Exact same hard hazard limit in all six arms."""
import json
import csv
from statistics import median
import numpy as np
from gate32 import W,R,S,read,digest,success
from source_motion import TAGS,SEEDS,check
from measurex import COLUMNS,HORIZONS
from aggregatex import combine,seed_mean
from cross4 import resample,DIMS

OUT=R/"tables"
GROUPS={"nominal":(0,256),"low":(256,320)}
PRIMARY=(("all_ste","raw"),("all_ste","fill"))
EXTRA=(("all","fill"),("all_ste","all"),("fill_ste","fill"),("all_ste","fill_ste"),("all","raw"),("fill_ste","raw"))
REFERENCE=tuple((k,"full") for k in TAGS[1:])


def save(name,rows):
    with (OUT/f"{name}.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_all():
    arrays={k:[] for k in TAGS}
    timings=[]
    for seed in SEEDS:
        z=read(R/f"score/scoreMotion_{seed}.json")["result"]
        path=S/f"stats/motion_{seed}.npz"
        assert digest(path)==z["stats_sha"] and z["panel"]==digest(R/"panel.json") and z["limit"]==1.
        assert z["work_units"]==320*6 and z["scored_steps"]==320*6*128
        with np.load(path,allow_pickle=False) as f:
            if seed==SEEDS[0]:
                valid=f["valid"]
                mode=f["mode"]
            assert np.array_equal(f["mode"],mode) and np.array_equal(f["valid"],valid)
            for k in TAGS:
                v=f[k]
                assert v.shape==(320,4,len(COLUMNS)) and np.isfinite(v).all()
                assert np.array_equal(v[...,2]+v[...,4],v[...,9])
                assert np.array_equal(v[...,2]+v[...,3],v[...,8])
                assert not v[256:,-1,9].any()
                arrays[k].append(v)
        for j,b in enumerate(z["groups"]):
            assert j==b["batch"] and set(b["paths"])==set(TAGS)
            for order,(k,row) in enumerate(b["paths"].items()):
                assert row["finite"] and not row["violations"] and row["steps"]==128 and row["n"]==64
                assert max(row["residual"])<=32*np.finfo(np.float32).eps
                timings.append(dict(seed=seed,batch=j,name=k,order=order,seconds=row["seconds"],peak=row["peak"],
                                    cuda_ms=row["gpu_ms"],score_s=row["score_s"],force=row["residual"][0],
                                    torque=row["residual"][1],momentum=row["residual"][2]))
    assert np.bincount(mode[:256]).tolist()==[64]*4 and np.bincount(mode[256:]).tolist()==[16]*4
    assert valid[:,-1].all() and len(timings)==240
    return {k:np.stack(v,axis=1) for k,v in arrays.items()},timings,mode,valid


def statistics(arrays,valid):
    metrics=[]
    singles=[]
    for name,v in arrays.items():
        for group,(a,b) in GROUPS.items():
            for j,h in enumerate(HORIZONS):
                good=valid[a:b,j]
                if not good.any():
                    continue
                x=v[a:b,:,j][good]
                key=dict(group=group,name=name,h=h,n=len(x))
                values=[combine(x[:,i]) for i in range(len(SEEDS))]
                metrics.append(dict(**key,**seed_mean(values)))
                for seed,vals in zip(SEEDS,values):
                    singles.append(dict(**key,seed=seed,**vals))
    return metrics,singles


def evidence(arrays,mode,valid):
    data={}
    for k,y in arrays.items():
        z=y[:256]
        feat=[z[:,:,1,0],z[:,:,2,0],z[:,:,3,0],z[:,:,3,1],z[:,:,3,COLUMNS.index("whole_pos")],
              z[:,:,3,COLUMNS.index("whole_vel")]]
        data[k+"32"]=np.stack(feat,-1)
        # One compact, auditable metrics file per arm. No raw states or privileged target fields.
        def iter_rows():
            for i in range(320):
                for j,seed in enumerate(SEEDS):
                    last=y[i,j,-1]
                    yield dict(case=i,seed=seed,mode=int(mode[i]),valid8=int(valid[i,1]),valid16=int(valid[i,2]),
                               p8=y[i,j,1,0],p16=y[i,j,2,0],end=last[0],vel=last[1],window=last[17],
                               window_velocity=last[18],tp=int(last[2]),fp=int(last[3]),fn=int(last[4]))
        save("details_"+k,list(iter_rows()))
    comparisons=[(a+"32",b+"32") for a,b in PRIMARY+EXTRA+REFERENCE]
    pairs=resample(data,{"32":valid[:256]},comparisons,draws=50000,rng=2026124350)
    for row in pairs:
        row["left"]=row["left"][:-2]
        row["right"]=row["right"][:-2]
    return pairs


def decide(metrics,pairs):
    values={(m["group"],m["name"]):m for m in metrics if m["h"]=="end"}
    out=[]
    for a,b in PRIMARY:
        p=next(r for r in pairs if r["left"]==a and r["right"]==b and r["metric"]=="end")
        diff=values["nominal",a]["f1"]-values["nominal",b]["f1"]
        fp=values["low",a]["fp"]
        vel=next(r for r in pairs if r["left"]==a and r["right"]==b and r["metric"]=="vel")["relative"]
        win=vel<=.02 and p["both_hi975"]<0 and p["wins"]>=6 and diff>=0 and fp==0
        out.append(dict(arm=a,ref=b,delta=p["delta"],lo=p["both_lo975"],hi=p["both_hi975"],wins=p["wins"],
                        relative=p["relative"],velocity=vel,f1_delta=diff,low_fp=fp,accepted=bool(win)))
    return out


def main():
    lock=check()
    q=success("score",8)
    assert lock["at"]<read(R/"panel.json")["at"]<q["registered"]
    arrays,timings,mode,valid=load_all()
    metrics,seeds=statistics(arrays,valid)
    OUT.mkdir()
    pairs=evidence(arrays,mode,valid)
    perf=[]
    for name in TAGS:
        x=[r for r in timings if r["batch"]<4 and r["name"]==name]
        t=[r["seconds"] for r in x]
        assert len(x)==32
        perf.append(dict(name=name,n=32*64,batches=len(x),median=median(t),p95=float(np.quantile(t,.95)),
                         rate=64*len(t)/sum(t),peak=max(u["peak"] for u in x)))
    for key,rows in (("metrics",metrics),("seeds",seeds),("paired",pairs),("timings",timings),("performance",perf)):
        save(key,rows)
    summary=dict(stage="FT6",trajectories=len(timings)*64,substeps=len(timings)*64*128,n=256,low=64,origin=32,
                 limit=1.,seeds=len(SEEDS),primary=decide(metrics,pairs),panel=digest(R/"panel.json"),
                 lock=digest(R/"lock.json"),program=digest(W/"src/summary_motion.py"),violations=0,astra_calls=0)
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print(summary)
    for v in metrics:
        if v["group"]=="nominal" and v["h"]=="end":
            print(v["name"],v["pos"],v["vel"],v["f1"])


if __name__=="__main__":
    main()
