"""Sixteen fresh training chains, matched families, crossed confidence intervals."""
import csv
import json
from statistics import median
import numpy as np
from gate32 import S,R,W,read,digest,success
from panelr import FRESH,receipt,check
from measurex import COLUMNS
from aggregatex import combine,seed_mean
from crossed_r import HORIZONS,ARMS,paired,judge

OUT=R/"tables"


def emit(name,rows):
    with (OUT/f"{name}.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect():
    stats=[]
    logs=[]
    training=[]
    cases=[]
    for seed in FRESH:
        src=receipt(seed)
        for r in [src["ap"],src["temporal"],*src["heads"]["stages"]]:
            training.append(dict(seed=seed,stage=r["stage"],epochs=r["epochs"],batch=r["batch"],updates=r["updates"],
                                 windows=r["windows"],train_s=r["train_s"],wall_s=r["wall_s"],best=r["best"],
                                 chosen=r["chosen"],peak=r["peak"]))
        q=read(R/f"score/repeat_{seed}.json")["result"]
        assert q["panel"]==digest(R/"replica.json")
        f=S/f"stats/repeat_{seed}.npz"
        assert digest(f)==q["stats_sha"]
        with np.load(f,allow_pickle=False) as scores:
            result={k:scores[k] for k in scores.files}
        assert set(result)=={"valid19","valid32","mode",*ARMS}
        assert all(result[k].shape==(320,4,len(COLUMNS)) and np.isfinite(result[k]).all() for k in ARMS)
        assert q["policy"]==src["calibration"]["settings"]
        for group in q["groups"]:
            for k,p in group["paths"].items():
                assert p["n"]==64 and p["violations"]==0 and max(p["residual"])<=32*np.finfo(np.float32).eps
                logs.append(dict(seed=seed,batch=group["offset"]//64,path=k,n=64,steps=p["steps"],
                                 seconds=p["seconds"],cuda_ms=p["cuda_ms"],score_s=p["score_s"],peak=p["peak_mib"],
                                 calls=p["reads"],force=p["residual"][0],torque=p["residual"][1],momentum=p["residual"][2]))
        stats.append(result)
        cases.append(dict(seed=seed,seconds=src["seconds"],scale=q["policy"]["scale"],cut=q["policy"]["threshold"],
                          beta0=src["calibration"]["release"][0],beta1=src["calibration"]["release"][1],
                          beta2=src["calibration"]["release"][2],beta3=src["calibration"]["release"][3],
                          primary=src["heads"]["weights"],score_digest=q["stats_sha"]))
    assert len(logs)==16*5*5
    for key in ("mode","valid19","valid32"):
        assert all(np.array_equal(v[key],stats[0][key]) for v in stats)
    modes=stats[0]["mode"]
    assert np.bincount(modes[:256]).tolist()==[64]*4 and np.bincount(modes[256:]).tolist()==[16]*4
    masks={k:stats[0][f"valid{k}"] for k in (19,32)}
    assert all(v[:,-1].all() and not v[256:,:3].any() for v in masks.values())
    return {k:np.stack([s[k] for s in stats],1) for k in ARMS},masks,modes,logs,training,cases


def performance(logs):
    rates=[]
    for name in ARMS:
        group=[v for v in logs if v["path"]==name]
        times=[v["seconds"] for v in group]
        assert len(times)==80
        rates.append(dict(path=name,n=80*64,batches=80,median=median(times),p95=np.quantile(times,.95),
                          rate=80*64/sum(times),peak=max(z["peak"] for z in group),
                          calls=sum(z["calls"] for z in group)/(80*64*group[0]["steps"])))
    return rates


def aggregates(raw,masks,modes):
    points=[]
    sets=[]
    strata=[]
    for k,v in raw.items():
        at=int(k[-2:])
        valid=masks[at]
        for j,h in enumerate(HORIZONS):
            for group,sl in (("test",slice(0,256)),("low",slice(256,None))):
                ok=valid[sl,j]
                if not ok.any():
                    continue
                a=v[sl,:,j][ok]
                tag=dict(path=k,origin=at,h=h,group=group,n=int(ok.sum()))
                r=[combine(a[:,i]) for i in range(16)]
                avg=seed_mean(r)
                errors=a[:,:,0].mean(1)
                points.append(dict(**tag,**avg,p95=np.quantile(errors,.95),worst=errors.max()))
                for s,z in zip(FRESH,r):
                    sets.append(dict(**tag,seed=s,**z))
                if group=="low":
                    assert avg["true"]==0
                else:
                    for i,name in enumerate(("X","Y","biaxial","oblique")):
                        sel=a[modes[:256][ok]==i]
                        strata.append(dict(path=k,h=h,loading=name,n=len(sel),**seed_mean([combine(sel[:,l]) for l in range(16)])))
    return points,sets,strata


def families(raw,masks,modes,h,j):
    data=[]
    for i in range(256):
        for s in range(16):
            rec=dict(family=i,seed=101+s,mode=int(modes[i]),valid19=int(masks[19][i,j]),valid32=int(masks[32][i,j]))
            for name in ARMS:
                for field in ("pos","vel"):
                    rec[name+"_"+field]=raw[name][i,s,j,COLUMNS.index(field)]
            data.append(rec)
    emit("errors_"+h,data)


def main():
    q=check()
    assert read(R/"replica.json")["at"]<success("score",16)["registered"]
    raw,masks,modes,logs,training,cases=collect()
    rates=performance(logs)
    points,sets,strata=aggregates(raw,masks,modes)
    pairs=paired({k:x[:256,:,:,:2] for k,x in raw.items()},{k:x[:256] for k,x in masks.items()})
    gates=judge(pairs,points,rates)
    count=sum(x["n"] for x in logs)
    summary=dict(stage="P3.3R",seeds=list(FRESH),n=256,low=64,seal=digest(R/"seal.json"),panel=digest(R/"replica.json"),
                 valid={str(k):v[:256].sum(0).tolist() for k,v in masks.items()},gates=gates,
                 draws=q["draws"],rng=q["rng"],trajectories=count,substeps=sum(x["n"]*x["steps"] for x in logs),
                 max_residual={k:max(v[k] for v in logs) for k in ("force","torque","momentum")},
                 violations=0,replicated=[t["path"] for t in gates if t["replicated"]],astra_calls=0)
    OUT.mkdir()
    for j,h in enumerate(HORIZONS):
        families(raw,masks,modes,h,j)
    for name,data in (("training",training),("chains",cases),("metrics",points),("seeds",sets),("strata",strata),
                      ("paired",pairs),("gates",gates),("timing",logs),("performance",rates)):
        emit(name,data)
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print("PASS",summary,flush=True)


if __name__=="__main__":
    main()
