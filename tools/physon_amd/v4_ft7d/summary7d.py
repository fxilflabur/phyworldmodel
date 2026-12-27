"""Final pre-registered FT7D evaluation. No refitting or hidden field exposure."""
import json
from statistics import median
import numpy as np
from gate32 import R,S,W,digest,read,success
from inputs7 import FRAMES
from trial7d import assignment
from cases7d import check,connection,ORDER
from summary7 import OUT,write
from contrast7d import (LABELS,COLS,INDEX,PACK,P_INDEX,SPLITS,contrasts,verdict,average,event_metrics,packet_metrics)


def collect():
    raw={k:np.full((704,8,len(COLS)),np.nan) for k in LABELS}
    trace={k:np.full((704,8,32),np.nan) for k in LABELS}
    packet={k:np.full((704,8,1 if k.endswith("_LAST") else 4,len(PACK)),np.nan) for k in LABELS if k!="OPEN"}
    mode=np.full(704,-1)
    seen=np.zeros((704,8),bool)
    times=[]
    n=steps=0
    for job in range(32):
        seed,batches=assignment(job)
        j=seed-101
        r=read(R/f"score/scoreD_{job}.json")["result"]
        f=S/f"stats/final_{job}.npz"
        assert r["panel"]==digest(R/"panel.json") and r["score_hash"]==digest(f)
        assert r["seed"]==seed and r["blocks"]==list(batches)
        n+=r["work_units"]
        steps+=r["scored_steps"]
        with np.load(f,allow_pickle=False) as z:
            values={k:z[k] for k in z.files}
        for i,b in enumerate(batches):
            group,off=ORDER[b]
            log=r["logs"][i]
            assert log["batch"]==b and log["group"]==group and set(log["order"])==set(LABELS)
            target=slice(b*64,b*64+64)
            source=slice(i*64,i*64+64)
            assert not seen[target,j].any()
            seen[target,j]=True
            if mode[target.start]<0:
                mode[target]=values["mode"][source]
            assert np.array_equal(mode[target],values["mode"][source])
            for k in LABELS:
                raw[k][target,j]=values[k][source]
                trace[k][target,j]=values[k+"_curve"][source]
                if k!="OPEN":
                    packet[k][target,j]=values[k+"_pkt"][source]
                t=log["paths"][k]
                assert t["finite"] and not any(t["violations"]) and t["n"]==64
                assert max(t["residual"])<=32*np.finfo(np.float32).eps
                times.append(dict(prior="FT2",tag=k,batch=b,group=group,seed=seed,order=log["order"].index(k),
                              seconds=t["seconds"],peak=t["peak"],gpu_ms=t["gpu_ms"],score_s=t["score_s"],
                              force=t["residual"][0],torque=t["residual"][1],momentum=t["residual"][2]))
    assert seen.all() and len(times)*64==n==704*8*len(LABELS) and steps==n*128
    for k in LABELS:
        x=raw[k]
        assert np.isfinite(x).all() and np.isfinite(trace[k]).all()
        assert np.array_equal(trace[k][:,:,-1],x[:,:,0])
        assert np.array_equal(x[...,INDEX["future_true"]],raw["OPEN"][...,INDEX["future_true"]])
        if k!="OPEN":
            z=packet[k]
            assert np.isfinite(z).all()
            for label in ("direct","inferred"):
                assert np.array_equal(z[...,P_INDEX[label]].sum(2),x[...,INDEX[label]])
            for label in ("seen","known","reported"):
                assert np.array_equal(z[...,P_INDEX[label]],packet[k.split("_")[0]+"_K"][:,:,-z.shape[2]:,P_INDEX[label]])
    return raw,trace,packet,mode,times,n,steps


def details(x,mode):
    for i in range(len(x)):
        for j in range(8):
            yield dict(scene=i,mode=mode[i],seed=101+j,**{k:format(float(v),".13g") for k,v in zip(COLS,x[i,j])})


def main():
    q=check()
    connection(True)
    assert q["at"]<read(R/"panel.json")["at"]<success("score",32)["registered"]
    raw,trace,pkt,mode,timing,n,steps=collect()
    OUT.mkdir()
    metrics=[]
    seeds=[]
    stratified=[]
    events=[]
    perf=[]
    curves=[]
    for k in LABELS:
        x=raw[k]
        write("cells_FT2_"+k,details(x,mode))
        for group,(a,b) in SPLITS.items():
            assert np.bincount(mode[a:b]).tolist()==[(b-a)//4]*4
            label=dict(prior="FT2",tag=k,group=group,n=b-a)
            scores=[event_metrics(x[a:b,j]) for j in range(8)]
            metrics.append(dict(**label,**average(scores),p95=float(np.quantile(x[a:b,:,0].mean(1),.95))))
            seeds.extend(dict(**label,seed=101+j,**row) for j,row in enumerate(scores))
            for i in range(32):
                curves.append(dict(**label,frame=33+i,mean=float(trace[k][a:b,:,i].mean()),
                                   p95=float(np.quantile(trace[k][a:b,:,i].mean(1),.95))))
            if group=="main":
                for i,name in enumerate(("X","Y","biaxial","oblique")):
                    sub=x[a:b][mode[a:b]==i]
                    stratified.append(dict(tag=k,load=name,n=len(sub),**average([event_metrics(sub[:,j]) for j in range(8)])))
            if k!="OPEN":
                z=pkt[k][a:b]
                for i,f in enumerate(FRAMES[-z.shape[2]:]):
                    events.append(dict(**label,frame=f,**average([packet_metrics(z[:,j,i]) for j in range(8)])))
        data=[v for v in timing if v["group"]=="main" and v["tag"]==k]
        dt=[v["seconds"] for v in data]
        assert len(dt)==64
        m=median(dt)
        peak=max(v["peak"] for v in data)
        if k=="OPEN":
            t0,p0=m,peak
        perf.append(dict(prior="FT2",tag=k,n=64,median=m,p95=float(np.quantile(dt,.95)),peak=peak,
                         throughput=64*len(dt)/sum(dt),time_ratio=m/t0,memory_ratio=peak/p0,passed=m/t0<=2 and peak/p0<=2))
    paired=contrasts(raw,"main")+contrasts(raw,"stress")
    gates,summary=verdict(paired,metrics,perf)
    for name,rows in (("metrics",metrics),("seeds",seeds),("events",events),("loads",stratified),
                      ("timing",timing),("performance",perf),("paired",paired),("gates",gates),("curve",curves)):
        write(name,rows)
    pick="HR" if all(r["approved"] for r in summary) else "R"
    final=dict(stage="FT7D",trajectories=n,substeps=steps,scenes=704,main=512,low=64,stress=128,
               lock=digest(R/"lock.json"),panel=digest(R/"panel.json"),program=digest(W/"src/summary7d.py"),
               residual={k:max(v[k] for v in timing) for k in ("force","torque","momentum")},summary=summary,
               recommended=pick,violations=0,astra_calls=0)
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(final,f,indent=2,allow_nan=False)
        f.write("\n")
    print(final,flush=True)
    for r in gates:
        print(r,flush=True)


if __name__=="__main__":
    assert __debug__
    main()
