"""Generate the FT7B read-only evidence tables and fixed decisions."""
import json
import numpy as np
from statistics import median
from gate32 import R,S,W,read,digest,success
from trial7 import assignment
from separate7 import check,original,ORDER,TAGS
from contrast7b import (LABELS,METHODS,SPLITS,CONDITIONS,PARENTS,event_metrics,packet_metrics,average,
                        pairs,gates,INDEX,P_INDEX,COLS,PACK)
from summary7 import write,details,OUT


def collect():
    raw={p:{k:np.full((320,8,len(COLS)),np.nan) for k in LABELS} for p in PARENTS}
    packet={p:{k:np.full((320,8,4,len(PACK)),np.nan) for k in LABELS} for p in PARENTS}
    modes=np.full(320,-1)
    hit=np.zeros((320,8,2),bool)
    timing=[]
    n=steps=0
    for job in range(32):
        p,seed,batches=assignment(job)
        path=S/f"stats/trial_{job}.npz"
        r=read(R/f"score/checkB_{job}.json")["result"]
        assert r["job"]==job and r["parent"]==p and r["seed"]==seed and list(batches)==r["blocks"]
        assert digest(path)==r["score_hash"] and r["panel"]==digest(R/"panel.json")
        j=seed-101
        n+=r["work_units"]
        steps+=r["scored_steps"]
        with np.load(path,allow_pickle=False) as f:
            data={k:f[k] for k in f.files}
        for index,b in enumerate(batches):
            group,start=ORDER[b]
            a=r["logs"][index]
            sl=slice(64*b,64*b+64)
            src=slice(64*index,64*index+64)
            assert a["batch"]==b and a["group"]==group and a["offset"]==start
            assert set(a["order"])==set(LABELS)
            if modes[sl.start]<0:
                modes[sl]=data["mode"][src]
            assert np.array_equal(modes[sl],data["mode"][src])
            assert not hit[sl,j,PARENTS.index(p)].any()
            hit[sl,j,PARENTS.index(p)]=True
            for tag in LABELS:
                raw[p][tag][sl,j]=data[tag][src]
                packet[p][tag][sl,j]=data[tag+"_pkt"][src]
                t=a["paths"][tag]
                assert not any(t["violations"]) and t["finite"] and t["n"]==64
                assert max(t["residual"])<=32*np.finfo(np.float32).eps
                timing.append(dict(prior=p,tag=tag,batch=b,group=group,seed=seed,order=a["order"].index(tag),
                              seconds=t["seconds"],peak=t["peak"],gpu_ms=t["gpu_ms"],score_s=t["score_s"],
                              force=t["residual"][0],torque=t["residual"][1],momentum=t["residual"][2]))
    assert hit.all() and len(timing)*64==n==320*16*16 and steps==128*n
    for p in PARENTS:
        for k,x in raw[p].items():
            z=packet[p][k]
            assert np.isfinite(x).all() and np.isfinite(z).all()
            for c in ("direct","inferred"):
                assert np.array_equal(z[...,P_INDEX[c]].sum(2),x[...,INDEX[c]])
            for c in ("seen","known","reported"):
                assert np.array_equal(z[...,P_INDEX[c]],packet[p][k.split("_")[0]+"_K"][...,P_INDEX[c]])
            if k.endswith(("_K","_N","_C")):
                assert not x[...,INDEX["inferred"]].any()
            if k.startswith("X_"):
                assert not x[...,INDEX["direct"]].any()
            assert np.array_equal(x[...,INDEX["future_true"]],raw[p]["X_K"][...,INDEX["future_true"]])
    return raw,packet,modes,timing,n,steps


def main():
    assert __debug__ and TAGS==LABELS
    original(True)
    lock=check()
    assert lock["at"]<read(R/"panel.json")["at"]<success("score",32)["registered"]
    raw,pkt,modes,timing,n,steps=collect()
    metrics=[]
    seeds=[]
    events=[]
    speed=[]
    OUT.mkdir()
    for p in PARENTS:
        for tag in LABELS:
            x=raw[p][tag]
            write(f"cells_{p}_{tag}",details(x,modes))
            for group,(a,b) in SPLITS.items():
                assert np.bincount(modes[a:b]).tolist()==[(b-a)//4]*4
                header=dict(prior=p,tag=tag,group=group,n=b-a)
                scores=[event_metrics(x[a:b,j]) for j in range(8)]
                seeds.extend(dict(**header,seed=101+j,**s) for j,s in enumerate(scores))
                metrics.append(dict(**header,**average(scores),p95=float(np.quantile(x[a:b,:,0].mean(1),.95))))
                for i,f in enumerate(lock["times"]):
                    events.append(dict(**header,frame=f,**average([packet_metrics(pkt[p][tag][a:b,j,i]) for j in range(8)])))
            data=[v for v in timing if v["prior"]==p and v["tag"]==tag and v["group"]=="main"]
            dt=[v["seconds"] for v in data]
            assert len(dt)==32
            m=median(dt)
            high=max(v["peak"] for v in data)
            if tag.endswith("_K"):
                old,peak=m,high
            speed.append(dict(prior=p,tag=tag,n=len(dt),median=m,p95=float(np.quantile(dt,.95)),peak=high,
                              throughput=64*len(dt)/sum(dt),vs_k=m/old,memory_ratio=high/peak))
    contrasts=pairs(raw)
    verdict=gates(contrasts,metrics)
    for key,rows in (("seeds",seeds),("metrics",metrics),("paired",contrasts),("events",events),
                     ("performance",speed),("timing",timing),("gates",verdict)):
        write(key,rows)
    summary=[]
    for p in PARENTS:
        for c in CONDITIONS:
            vals={x["ref"]:x["passed"] for x in verdict if x["prior"]==p and x["mode"]==c}
            summary.append(dict(prior=p,mode=c,drop_stiffness=vals["M"],quality=vals["K"] and vals["N"],memory=vals["I"]))
    final=dict(stage="FT7B",trajectories=n,substeps=steps,scenes=320,main=256,low=64,residual={k:max(t[k] for t in timing)
               for k in ("force","torque","momentum")},decisions=summary,violations=0,astra_calls=0,program=digest(W/"src/summary7b.py"),
               lock=digest(R/"lock.json"),panel=digest(R/"panel.json"))
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(final,f,indent=2,allow_nan=False)
        f.write("\n")
    print(final,flush=True)


if __name__=="__main__":
    main()
