"""Summarize the locked FT7 experiment. Commit sufficient statistics without bulk labels."""
import json
import csv
from pathlib import Path
from statistics import mean,median
import numpy as np
from gate32 import R,S,W,read,digest,success
from inputs7 import SEEDS,FRAMES
import panel7
from score7 import assignment
from statistics7 import (PARENTS,SPLITS,METHODS,CONDITIONS,TAGS,COLS,INDEX,PACK,P_INDEX,PAIRS,
                         event_metrics,packet_metrics,average,contrast,decisions)

OUT=R/"tables"


def write(name,rows):
    rows=list(rows)
    with (OUT/f"{name}.csv").open("x",encoding="utf8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    assert (OUT/f"{name}.csv").stat().st_size<2500000,name


def collect():
    scalar={p:{k:np.full((448,8,len(COLS)),np.nan) for k in TAGS} for p in PARENTS}
    groups={p:{k:np.full((448,8,1 if k.endswith("LAST") else 4,len(PACK)),np.nan)
               for k in TAGS if k!="OPEN"} for p in PARENTS}
    modes=np.full(448,-1)
    seen=np.zeros((448,8,2),bool)
    times=[]
    units=steps=0
    for job in range(32):
        parent,seed,batches=assignment(job)
        j=seed-101
        path=S/f"stats/observer_{job}.npz"
        row=read(R/f"score/score7_{job}.json")["result"]
        assert row["parent"]==parent and row["seed"]==seed and row["blocks"]==list(batches)
        assert row["panel"]==digest(R/"panel.json") and digest(path)==row["score_hash"]
        with np.load(path,allow_pickle=False) as a:
            z={k:a[k] for k in a.files}
        units+=row["work_units"]
        steps+=row["scored_steps"]
        for b,ix in enumerate(batches):
            g,start=panel7.RUNS[ix]
            r=row["logs"][b]
            assert r["group"]==g and r["offset"]==start and set(r["order"])==set(TAGS) and r["batch"]==ix
            loc=slice(b*64,(b+1)*64)
            h=SPLITS[g][0]+start
            span=slice(h,h+64)
            pi=PARENTS.index(parent)
            assert not seen[span,j,pi].any()
            seen[span,j,pi]=True
            if modes[h]<0:
                modes[span]=z["mode"][loc]
            assert np.array_equal(modes[span],z["mode"][loc])
            for k in TAGS:
                scalar[parent][k][span,j]=z[k][loc]
                if k!="OPEN":
                    groups[parent][k][span,j]=z[k+"_pkt"][loc]
                q=r["paths"][k]
                assert q["n"]==64 and q["frames"]==33 and q["finite"] and not any(q["violations"])
                assert max(q["residual"])<=32*np.finfo(np.float32).eps
                times.append(dict(prior=parent,seed=seed,batch=ix,group=g,tag=k,order=r["order"].index(k),
                                  seconds=q["seconds"],gpu_ms=q["gpu_ms"],peak=q["peak"],score_s=q["scoring_s"],
                                  force=q["residual"][0],torque=q["residual"][1],momentum=q["residual"][2]))
    assert seen.all() and steps==128*units and units==64*len(times)==448*16*11
    for a,b in SPLITS.values():
        assert np.bincount(modes[a:b]).tolist()==[(b-a)//4]*4
    for p in PARENTS:
        for tag,x in scalar[p].items():
            assert np.isfinite(x).all()
            def v(k):
                return x[:,:,INDEX[k]]
            assert np.array_equal(v("tp")+v("fn"),v("future_true"))
            assert np.array_equal(v("tp")+v("fp"),v("future_pred"))
            assert np.array_equal(v("all_tp")+v("all_fp"),v("direct")+v("inferred")+v("physical"))
            assert np.array_equal(v("future_true"),scalar[p]["OPEN"][:,:,INDEX["future_true"]])
            if not tag.startswith("XB"):
                assert not v("direct").any()
            if tag=="OPEN" or tag.endswith(("_K","_N")):
                assert not v("inferred").any()
        for tag,t in groups[p].items():
            assert np.isfinite(t).all()
            for k in ("direct","inferred"):
                assert np.array_equal(t[...,P_INDEX[k]].sum(2),scalar[p][tag][...,INDEX[k]])
        for k in ("seen","known","reported"):
            for mode in CONDITIONS:
                pt=groups[p][mode+"_K"][...,P_INDEX[k]]
                for arm in METHODS:
                    r=groups[p][mode+"_"+arm][...,P_INDEX[k]]
                    assert np.array_equal(pt[:,:,-r.shape[2]:],r)
    return scalar,groups,modes,times,units,steps


def details(x,modes):
    for i in range(448):
        for j,s in enumerate(SEEDS):
            yield dict(scene=i,mode=modes[i],seed=s,**{k:format(float(v),".14g") for k,v in zip(COLS,x[i,j])})


def stats(scalars,groups,modes):
    metrics=[]
    events=[]
    people=[]
    readings=[]
    strata=[]
    for p in PARENTS:
        for tag,x in scalars[p].items():
            write(f"cells_{p}_{tag}",details(x,modes))
            for group,(a,b) in SPLITS.items():
                key=dict(prior=p,tag=tag,group=group,n=b-a)
                vals=[event_metrics(x[a:b,i]) for i in range(8)]
                metrics.append(dict(**key,**average(vals),p95=float(np.quantile(x[a:b,:,0].mean(1),.95))))
                people.extend(dict(**key,seed=s,**v) for s,v in zip(SEEDS,vals))
                if group=="main":
                    for i,name in enumerate(("X","Y","biaxial","oblique")):
                        part=x[a:b][modes[a:b]==i]
                        strata.append(dict(prior=p,tag=tag,load=name,n=len(part),
                                           **average([event_metrics(part[:,j]) for j in range(8)])))
                if tag=="OPEN":
                    continue
                pkt=groups[p][tag][a:b]
                for i,t in enumerate(FRAMES[-pkt.shape[2]:]):
                    values=[packet_metrics(pkt[:,j,i]) for j in range(8)]
                    events.append(dict(**key,frame=t,**average(values)))
                    readings.extend(dict(**key,frame=t,seed=s,**v) for s,v in zip(SEEDS,values))
    return metrics,events,people,readings,strata


def performance(timing):
    rows=[]
    for p in PARENTS:
        for k in TAGS:
            z=[t for t in timing if t["prior"]==p and t["tag"]==k and t["group"]=="main"]
            assert len(z)==32
            vals=[r["seconds"] for r in z]
            sec=median(vals)
            peak=max(t["peak"] for t in z)
            if k=="OPEN":
                base=sec
                memory=peak
            rows.append(dict(prior=p,tag=k,n=len(z),median=sec,p95=float(np.quantile(vals,.95)),peak=peak,
                         throughput=len(vals)*64/sum(vals),time_ratio=sec/base,memory_ratio=peak/memory,
                         passed=sec/base<=2 and peak/memory<=2))
    return rows


def main():
    lock=panel7.check(True)
    assert tuple(panel7.TAGS)==TAGS and tuple(panel7.PAIRINGS)==PAIRS
    assert read(R/"panel.json")["at"]<success("score",32)["registered"]
    assert lock["boot"]==50000 and lock["rng"]==2026127150
    scalar,groups,modes,timing,units,steps=collect()
    OUT.mkdir()
    metrics,events,people,readings,strata=stats(scalar,groups,modes)
    perf=performance(timing)
    paired=[]
    for group in ("main","stress"):
        a,b=SPLITS[group]
        pairs=contrast({p:{k:v[a:b] for k,v in all_paths.items()} for p,all_paths in scalar.items()},
                       random=lock["rng"]+int(group=="stress"))
        paired.extend(dict(group=group,**t) for t in pairs)
    verdicts=decisions([r for r in paired if r["group"]=="main"],metrics)
    summary=[]
    for p in PARENTS:
        for group in CONDITIONS:
            gates={r["ref"]:r for r in verdicts if r["prior"]==p and r["mode"]==group}
            cost=next(t["passed"] for t in perf if t["prior"]==p and t["tag"]==group+"_M")
            joint=gates["K"]["passed"] and gates["N"]["passed"]
            summary.append(dict(prior=p,mode=group,quality=joint,memory=gates["I"]["passed"],cost=cost,
                                complete=joint and cost and gates["I"]["passed"]))
    for name,rows in (("metrics",metrics),("seeds",people),("events",events),("event_seeds",readings),
                      ("timing",timing),("performance",perf),("paired",paired),("gates",verdicts),("loads",strata)):
        write(name,rows)
    final=dict(stage="FT7",trajectories=units,substeps=steps,scenes=448,main=256,low=64,stress=128,
               panel=digest(R/"panel.json"),lock=digest(R/"lock.json"),program=digest(W/"src/summary7.py"),
               summary=summary,violations=0,residual={k:max(q[k] for q in timing) for k in ("force","torque","momentum")},
               astra_calls=0)
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(final,f,indent=2,allow_nan=False)
        f.write("\n")
    print(final)
    for r in metrics:
        if r["group"]=="main":
            print(r["prior"],r["tag"],*[round(r[k],6) if r[k] is not None else None for k in ("pos","vel","f1","kin_abs")])


if __name__=="__main__":
    assert __debug__
    main()
