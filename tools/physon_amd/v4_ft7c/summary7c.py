"""FT7C evidence export. Score fixed-tape identification independently of predictive transfer."""
from statistics import median
import csv
import json
import numpy as np
from gate32 import R,S,W,digest,success,read
from summary7 import write,OUT
from closed7c import assignment,READINGS
from cases7c import check,ORDER
from inputs7 import FRAMES
from tests7c import (TAGS,COLS,PACK,INDEX,P_INDEX,CONDITIONS,FIXED,SPLITS,event_metrics,packet_metrics,
                     average,compare,decide)


def collect():
    raw={k:np.full((320,8,len(COLS)),np.nan) for k in TAGS}
    pkt={k:np.full((320,8,4,len(PACK)),np.nan) for k in TAGS}
    fixed={k:np.full((320,8,4,len(FIXED)),np.nan) for k in TAGS if k[-1] in "LTGH"}
    hit=np.zeros((320,8),bool)
    modes=np.full(320,-1)
    timing=[]
    units=steps=0
    for job in range(16):
        seed,batches=assignment(job)
        j=seed-101
        d=read(R/f"score/scoreC_{job}.json")["result"]
        path=S/f"stats/transfer_{job}.npz"
        assert d["panel"]==digest(R/"panel.json") and digest(path)==d["score_hash"]
        assert d["seed"]==seed and d["blocks"]==list(batches)
        units+=d["work_units"]
        steps+=d["scored_steps"]
        with np.load(path,allow_pickle=False) as f:
            arrays={k:f[k] for k in f.files}
        for i,b in enumerate(batches):
            group,off=ORDER[b]
            z=d["logs"][i]
            sl=slice(64*b,64*b+64)
            old=slice(64*i,64*i+64)
            assert z["group"]==group and z["offset"]==off and z["batch"]==b and set(z["order"])==set(TAGS)
            assert not hit[sl,j].any()
            hit[sl,j]=True
            if modes[sl.start]<0:
                modes[sl]=arrays["mode"][old]
            assert np.array_equal(modes[sl],arrays["mode"][old])
            for k in TAGS:
                raw[k][sl,j]=arrays[k][old]
                pkt[k][sl,j]=arrays[k+"_pkt"][old]
                if k in fixed:
                    fixed[k][sl,j]=arrays[k+"_fixed"][old]
                t=z["paths"][k]
                assert t["n"]==64 and not any(t["violations"]) and t["finite"]
                assert max(t["residual"])<=32*np.finfo(np.float32).eps
                timing.append(dict(prior="FT2",tag=k,seed=seed,group=group,batch=b,order=z["order"].index(k),
                              seconds=t["seconds"],peak=t["peak"],gpu_ms=t["gpu_ms"],score_s=t["score_s"],
                              force=t["residual"][0],torque=t["residual"][1],momentum=t["residual"][2]))
    assert units==64*len(timing)==320*8*len(TAGS) and steps==units*128 and hit.all()
    for k in TAGS:
        assert np.isfinite(raw[k]).all() and np.isfinite(pkt[k]).all()
        assert np.array_equal(raw[k][...,INDEX["future_true"]],raw["X_K"][...,INDEX["future_true"]])
        if k in fixed:
            assert np.isfinite(fixed[k]).all()
            np.testing.assert_array_equal(fixed[k][...,10:],fixed[k.split("_")[0]+"_L"][...,10:])
        for name in ("seen","known","reported"):
            np.testing.assert_array_equal(pkt[k][...,P_INDEX[name]],pkt[k.split("_")[0]+"_K"][...,P_INDEX[name]])
    return raw,pkt,fixed,modes,timing,units,steps


def export(values,columns,mode):
    assert values.shape==(320,8,len(columns))
    for i in range(len(values)):
        for j in range(8):
            yield dict(scene=i,mode=mode[i],seed=101+j,
                       **{k:format(float(v),".14g") for k,v in zip(columns,values[i,j])})


def main():
    q=check()
    assert tuple(q["paths"])==TAGS and READINGS==FIXED
    assert q["at"]<read(R/"panel.json")["at"]<success("score",16)["registered"]
    raw,pkt,fixed,modes,timing,units,steps=collect()
    metrics=[]
    seeds=[]
    measured=[]
    events=[]
    perf=[]
    OUT.mkdir()
    for k in TAGS:
        write("cells_FT2_"+k,export(raw[k],COLS,modes))
        if k in fixed:
            write("fixed_"+k,export(fixed[k][:,:,-1],FIXED,modes))
        for group,(a,b) in SPLITS.items():
            assert np.bincount(modes[a:b]).tolist()==[(b-a)//4]*4
            header=dict(prior="FT2",tag=k,n=b-a,group=group)
            vals=[event_metrics(raw[k][a:b,j]) for j in range(8)]
            seeds.extend(dict(**header,seed=101+j,**v) for j,v in enumerate(vals))
            metrics.append(dict(**header,**average(vals),p95=float(np.quantile(raw[k][a:b,:,0].mean(1),.95))))
            for i,f in enumerate(FRAMES):
                events.append(dict(**header,frame=f,**average([packet_metrics(pkt[k][a:b,j,i]) for j in range(8)])))
                if k in fixed:
                    measured.append(dict(**header,frame=f,**dict(zip(FIXED,fixed[k][a:b,:,i].mean((0,1))))))
        values=[t for t in timing if t["tag"]==k and t["group"]=="main"]
        dt=[t["seconds"] for t in values]
        assert len(dt)==32
        m=median(dt)
        high=max(t["peak"] for t in values)
        if k.endswith("_K"):
            base,peak=m,high
        perf.append(dict(prior="FT2",tag=k,n=len(dt),median=m,p95=float(np.quantile(dt,.95)),peak=high,
                         throughput=len(dt)*64/sum(dt),vs_k=m/base,memory_ratio=high/peak))
    pairs=compare(raw,fixed)
    gates=decide(pairs,metrics)
    for name,rows in (("metrics",metrics),("seeds",seeds),("timing",timing),("events",events),
                      ("performance",perf),("identification",measured),("paired",pairs),("gates",gates)):
        write(name,rows)
    final=dict(stage="FT7C",trajectories=units,substeps=steps,scenes=320,n=256,low=64,lock=digest(R/"lock.json"),
               panel=digest(R/"panel.json"),program=digest(W/"src/summary7c.py"),violations=0,astra_calls=0,
               residual={k:max(t[k] for t in timing) for k in ("force","torque","momentum")},gates=gates)
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(final,f,indent=2,allow_nan=False)
        f.write("\n")
    print(final,flush=True)


if __name__=="__main__":
    assert __debug__
    main()
