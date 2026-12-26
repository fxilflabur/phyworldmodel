"""Compare physically executed spatial paths under the registered paired criteria."""
import csv
import json
from statistics import mean,median
import numpy as np

from gate32 import R,S,digest,read,success
from panelz import check
from predictz import paths
from effects import weights
from aggregatex import combine,seed_mean
from measurex import COLUMNS,HORIZONS
from spatial import TYPES

SEEDS=range(42,47)
OUT=R/"tables"
IDX={k:i for i,k in enumerate(COLUMNS)}
PRIMARY=(("A2","A1"),("A4","A3"))
EXTRA=(("A2","Mean"),("A3","A2"),("A4","A2"),("A4","A1"),("A2","A2random"),
       ("A2","A2strain"),("A2","A2full"),("F0","A4"),("A1","Mean"))
MODES=("X","Y","biaxial","oblique")


def emit(name,data):
    with (OUT/(name+".csv")).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def train_table():
    result=[]
    for seed in SEEDS:
        for code in "DRF":
            meta=read(R/f"fit/train{code}_{seed}.json")["result"]
            duration=min(v["train_s"] for v in meta["stages"])
            for stage in meta["stages"]:
                epochs=stage["curve"]
                complete=[r for r in epochs if r["train_s"]<=duration+1.e-8]
                assert complete
                result.append(dict(arm=meta["arm"],seed=seed,path=stage["kind"],params=stage["params"],bs=stage["batch"],
                                   n=stage["windows"],epochs=stage["epochs"],best_epoch=stage["chosen"],dev=stage["best"],
                                   gpu_s=stage["train_s"],wall_s=stage["wall_s"],rate=stage["rate"],
                                   cap_s=duration,cap_epochs=len(complete),cap_dev=min(v["dev"] for v in complete)))
    emit("training",result)


def inspect(arm,seed):
    q=read(R/f"score/roll{arm}_{seed}.json")["result"]
    path=S/f"stats/roll{arm}_{seed}.npz"
    assert digest(path)==q["stats_sha"]
    with np.load(path,allow_pickle=False) as z:
        contents={k:z[k] for k in z.files}
    assert set(contents)=={"mode","valid",*paths(arm)}
    output=[]
    for g in q["groups"]:
        for name,b in g["branches"].items():
            assert b["n"]==64 and b["steps"]==180 and not b["violations"]
            assert max(b["residual"])<=32*np.finfo(np.float32).eps
            output.append(dict(arm=arm,seed=seed,path=name,offset=g["offset"],n=64,steps=180,
                               seconds=b["seconds"],cuda_ms=b["cuda_ms"],peak_mib=b["peak_mib"],score_s=b["score_s"],
                               reads=b["reads"],eligible=b["eligible"],force=b["residual"][0],torque=b["residual"][1],
                               momentum=b["residual"][2]))
    return contents,output


def speed(records,arm):
    rows=[]
    for k in paths(arm):
        sel=[q for q in records if q["arm"]==arm and q["path"]==k]
        assert len(sel)==25
        dt=[z["seconds"] for z in sel]
        read=sum(x["reads"] for x in sel)
        available=sum(x["eligible"] for x in sel)
        rate=1600/sum(dt)
        row=dict(arm=arm,path=k,n=1600,batches=len(sel),median=median(dt),p95=np.quantile(dt,.95),
                 rate=rate,peak=max(x["peak_mib"] for x in sel),mean_reads=read/(1600*180),
                 share=read/available if available>0 else 0.)
        rows.append(row)
    base=next(z for z in rows if z["path"]=="A0")
    for z in rows:
        z["time_ratio"]=z["median"]/base["median"]
        z["peak_ratio"]=z["peak"]/base["peak"]
    return rows


def resample(w,x,ok,k):
    if k in ("f1","cross_f1"):
        prefix="" if k=="f1" else "cross_"
        tp,fp,fn=[x[:,:,IDX[prefix+f]] for f in ("tp","fp","fn")]
        hit=w@(tp*ok).T
        den=w@((2*tp+fp+fn)*ok).T
        return np.divide(2*hit,den,out=np.zeros_like(hit),where=den>0).mean(1)
    y=x[:,:,IDX[k]]
    if k=="nll":
        y=y/x[:,:,IDX["active"]]
    return (w@(y.mean(0)*ok))/(w@ok.astype(float))


def contrasts(out,mat,arm,h,j,ok,w,seeded):
    items=[("A0","record"),*PRIMARY,*EXTRA]+[(k,"A0") for k in paths(arm) if k not in ("record","A0")]
    assert len(set(items))==len(items)
    for key in ("pos","vel","whole_pos","f1","cross_f1","nll"):
        if (h!="end" and key=="whole_pos") or (h=="before" and key in ("f1","cross_f1")):
            continue
        scores={k:resample(w,v[:,:256,j],ok,key) for k,v in mat.items()}
        for left,right in items:
            if left not in mat or right not in mat:
                continue
            a=scores[left]
            b=scores[right]
            diff=a-b
            more=key in ("f1","cross_f1")
            lo,hi,l2,h2=np.quantile(diff[1:],[.025,.975,.0125,.9875])
            lhs=seeded[(left,h,key)]
            rhs=seeded[(right,h,key)]
            wins=sum(u>v if more else u<v for u,v in zip(lhs,rhs))
            out.append(dict(arm=arm,h=h,left=left,right=right,metric=key,n=int(ok.sum()),
                            base=b[0],estimate=a[0],delta=diff[0],relative=diff[0]/b[0] if b[0]!=0 else None,
                            lo=lo,hi=hi,lo975=l2,hi975=h2,seed_wins=wins,
                            primary=int(arm=="D" and h=="end" and key=="pos" and (left,right) in PRIMARY)))


def decision(rows,pairs,performance):
    verdict=[]
    for arm in ("R","D"):
        for kind in paths(arm)[2:]:
            def paired(h,k):
                return next(p for p in pairs if p["arm"]==arm and p["metric"]==k and p["h"]==h
                            and p["left"]==kind and p["right"]=="A0")
            speed=next(z for z in performance if z["arm"]==arm and z["path"]==kind)
            low=next(x for x in rows if x["group"]=="low" and x["arm"]==arm and x["path"]==kind)
            end=paired("end","pos")
            h16=paired("after16","pos")["relative"]
            vel=paired("end","vel")["relative"]
            f1=paired("end","f1")["delta"]
            t,m=speed["time_ratio"],speed["peak_ratio"]
            quality=bool(end["hi"]<0 and h16<=.02 and vel<=.02 and f1>=-.01 and low["fp"]==0)
            cost=bool(t<=1.5 and m<=2)
            verdict.append(dict(arm=arm,path=kind,relative_end=end["relative"],hi=end["hi"],cost16=h16,
                                cost_vel=vel,f1_change=f1,low_fp=low["fp"],time_ratio=t,peak_ratio=m,quality=quality,
                                cost=cost,replace=quality and cost))
    return verdict


def main():
    lock=check()
    q=success("score",10)
    assert read(R/"spatial.json")["at"]<q["registered"]
    w=np.concatenate([np.ones((1,256)),weights(rng=lock["rng"])])
    pairs=[]
    rows=[]
    details=[]
    family=[]
    timing=[]
    performance=[]
    strata=[]
    valid=modes=None
    for arm in ("D","R"):
        parts=[]
        for s in SEEDS:
            data,bench=inspect(arm,s)
            timing+=bench
            if valid is None:
                modes=data["mode"]
                valid=data["valid"]
            assert np.array_equal(valid,data["valid"]) and np.array_equal(modes,data["mode"])
            parts.append(data)
        assert np.bincount(modes[:256]).tolist()==[64]*4 and np.bincount(modes[256:]).tolist()==[16]*4
        assert valid[:,-1].all() and not valid[256:,:3].any()
        performance+=speed(timing,arm)
        mat={k:np.stack([v[k] for v in parts]) for k in paths(arm)}
        seeded={}
        for j,h in enumerate(HORIZONS):
            ok=valid[:256,j]
            for name,values in mat.items():
                assert values.shape==(5,320,4,len(COLUMNS)) and np.isfinite(values).all()
                for label,sl in (("test",slice(0,256)),("low",slice(256,None))):
                    mask=valid[sl,j]
                    if not mask.any():
                        continue
                    arr=values[:,sl,j][:,mask,:]
                    seed_rows=[combine(v) for v in arr]
                    tag=dict(arm=arm,path=name,h=h,group=label,n=int(mask.sum()))
                    base=seed_mean(seed_rows)
                    family_mean=arr[:,:,0].mean(0)
                    rows.append(dict(**tag,**base,p95=np.quantile(family_mean,.95),worst=family_mean.max()))
                    for seed,t in zip(SEEDS,seed_rows):
                        details.append(dict(**tag,seed=seed,**t))
                    if label=="test":
                        for k in base:
                            seeded[name,h,k]=[v[k] for v in seed_rows]
                        for mi,group in enumerate(MODES):
                            sub=values[:,:256,j][:,ok&(modes[:256]==mi)]
                            strata.append(dict(arm=arm,path=name,h=h,loading=group,n=sub.shape[1],
                                                **seed_mean([combine(v) for v in sub])))
            for i in range(256):
                family.append(dict(arm=arm,h=h,family=i,mode=int(modes[i]),valid=int(ok[i]),
                                   **{k:mat[k][:,i,j,0].mean() if k in mat else "" for k in paths("D")}))
            contrasts(pairs,mat,arm,h,j,ok,w,seeded)
    gates=decision(rows,pairs,performance)
    primary=[dict(**p,better=bool(p["hi975"]<0)) for p in pairs if p["primary"]]
    assert len(primary)==2
    OUT.mkdir()
    train_table()
    for key,data in (("paired",pairs),("metrics",rows),("seeds",details),("strata",strata),("family_pos",family),
                     ("timing",timing),("performance",performance),("decision",gates),("primary",primary)):
        emit(key,data)
    summary=dict(stage="P3.3A",seal=digest(R/"seal.json"),panel=digest(R/"spatial.json"),
                 n=256,low=64,valid=valid[:256].sum(0).tolist(),seeds=list(SEEDS),bootstrap=10000,
                 trajectories=sum(t["n"] for t in timing),substeps=sum(t["n"]*t["steps"] for t in timing),
                 max_residual={k:max(t[k] for t in timing) for k in ("force","torque","momentum")},
                 violations=0,trained=45,primary=primary,promotable=[[v["arm"],v["path"]] for v in gates if v["replace"]],
                 astra_calls=0)
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print("OK",summary)


if __name__=="__main__":
    main()
