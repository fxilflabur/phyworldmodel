"""Standalone outcome export from locked job-level arrays. No selection after scoring."""
import csv
import json
from statistics import median,mean
from pathlib import Path
import numpy as np
from gate32 import R,W,S,read,digest,success
from gatewave import assignment,sealed
from metrics7 import COLS
from quality9 import IMAGING,summarize
from confidence8 import COLUMNS
from evaluate10 import SCORE10
from analyse import STAGES,PATHS,GROUPS,metrics,contrast,decide

NAMES={"FT8":COLUMNS,"FT9":COLS,"FT10":SCORE10}
OUT=R/"tables"


def write(k,rows):
    rows=list(rows)
    f=OUT/(k+".csv")
    with f.open("x",newline="",encoding="utf8") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    assert f.stat().st_size<2500000,(k,f.stat().st_size)


def collect():
    streams={s:{p:np.full((448,8,len(NAMES[s])),np.nan) for p in PATHS[s]} for s in STAGES}
    fine={k:np.full((448,8,len(SCORE10)),np.nan) for k in (*PATHS["FT10"],"reference")}
    visual={p:np.full((448,8,4,len(IMAGING)),np.nan) for p in PATHS["FT9"] if p!="OPEN"}
    curves={s:{p:np.full((448,8,41 if s=="FT10" else 32),np.nan) for p in PATHS[s]} for s in STAGES}
    layouts={s:np.full(448,-1) for s in STAGES}
    costs=[]
    n=steps=0
    for stage in STAGES:
        arm="score"+stage[2:]
        for j in range(16):
            seed,batches=assignment(j)
            rec=read(R/f"score/{arm}_{j}.json")["result"]
            stem=arm if stage!="FT10" else "solid"
            f=S/f"stats/{stem}_{j}.npz"
            assert rec["stage"]==stage and rec["seed"]==seed and rec["blocks"]==list(batches)
            assert rec["panel"]==digest(R/"panel.json") and rec["hash"]==digest(f)
            n+=rec["work_units"]
            steps+=rec["scored_steps"]
            with np.load(f,allow_pickle=False) as a:
                values={k:a[k] for k in a.files}
            for i,b in enumerate(batches):
                src=slice(i*64,i*64+64)
                dest=slice(b*64,b*64+64)
                r=rec["logs"][i]
                assert b==r["batch"] and set(r["order"])==set(PATHS[stage])
                if seed==101:
                    layouts[stage][dest]=values["layout"][src]
                assert np.array_equal(layouts[stage][dest],values["layout"][src])
                for k in PATHS[stage]:
                    m=r["paths"][k]
                    assert m["finite"] and m["n"]==64 and not any(m["violations"])
                    assert max(m["residual"])<=(2.e-5 if stage=="FT10" else 32*np.finfo(np.float32).eps)
                    key=(dest,seed-101)
                    streams[stage][k][key]=values[k][src]
                    curves[stage][k][key]=values[k+"_curve"][src]
                    if stage=="FT9" and k!="OPEN":
                        visual[k][key]=values[k+"_sensor"][src]
                    if stage=="FT10":
                        fine[k][key]=values[k+"_fine"][src]
                        fine["reference"][key]=values["reference_fine"][src]
                    costs.append(dict(stage=stage,path=k,group=r["group"],seed=seed,batch=b,order=r["order"].index(k),
                                      seconds=m["seconds"],gpu_ms=m["gpu_ms"],peak=m["peak"],rate=m["rate"],
                                      post_s=m["post_s"],residual=max(m["residual"])))
    assert n==64*len(costs)==448*8*19 and steps==448*8*(15*128+4*160)
    assert np.array_equal(layouts["FT8"],layouts["FT9"])
    for stage,data in streams.items():
        for k,v in data.items():
            assert np.isfinite(v).all()
            names=NAMES[stage]
            assert len(names)==len(set(names))
            np.testing.assert_allclose(v[...,0],curves[stage][k][...,-1],atol=1.e-9)
            def col(t):
                return v[...,names.index(t)]
            assert np.array_equal(col("tp")+col("fn"),col("true_breaks" if stage=="FT10" else "future_true"))
            if stage!="FT10":
                assert np.array_equal(col("all_tp")+col("all_fp"),col("physical")+col("direct")+col("inferred"))
                if stage=="FT9" or k.startswith("X_"):
                    assert not col("direct").any()
                if stage=="FT8" and not k.endswith("_HR"):
                    assert not col("inferred").any()
                    assert np.array_equal(col("retracted"),col("retract_correct")+col("retract_wrong"))
    for arr in (*visual.values(),*fine.values()):
        assert np.isfinite(arr).all()
    return streams,curves,layouts,fine,visual,costs,n,steps


def cases(a,b,values,names,ids):
    for i in range(a,b):
        for j in range(8):
            yield dict(scene=i,seed=j+101,layout=int(ids[i]),
                       **{k:format(float(v),".13g") for k,v in zip(names,values[i,j])})


def sensor_rows(data):
    for i in range(len(data)):
        for j in range(8):
            for t in range(4):
                yield dict(scene=i,seed=101+j,frame=36+4*t,
                           **{k:format(float(v),".12g") for k,v in zip(IMAGING,data[i,j,t])})


def speed(costs):
    report=[]
    for s in STAGES:
        for k in PATHS[s]:
            subset=[r for r in costs if r["stage"]==s and r["path"]==k and r["group"]=="main"]
            times=[r["seconds"] for r in subset]
            assert len(times)==32
            report.append(dict(stage=s,path=k,batches=len(times),n=64*len(times),median=median(times),
                               p95=float(np.quantile(times,.95)),rate=2048/sum(times),peak=max(r["peak"] for r in subset)))
    return report


def main():
    assert __debug__
    lock=sealed(True)
    assert lock["paths"]=={k:list(v) for k,v in PATHS.items()}
    assert read(R/"panel.json")["at"]<success("score",48)["registered"]
    z,curves,layouts,fine,visual,costs,n,steps=collect()
    rows,perseed=metrics(z,NAMES)
    comparisons=[]
    for s in STAGES:
        for g in ("main","stress"):
            comparisons.extend(contrast(z,s,NAMES,g))
    outcomes=decide(rows,comparisons)
    OUT.mkdir()
    for stage in STAGES:
        for path,v in z[stage].items():
            write(stage+"_"+path+"_primary",cases(0,256,v,NAMES[stage],layouts[stage]))
            write(stage+"_"+path+"_controls",cases(256,448,v,NAMES[stage],layouts[stage]))
        write("metrics_"+stage,[q for q in rows if q["stage"]==stage])
        write("seeds_"+stage,[q for q in perseed if q["stage"]==stage])
    for k,v in fine.items():
        write("fine_"+k,cases(0,448,v,SCORE10,layouts["FT10"]))
    refined,_=metrics({"FT10":fine},NAMES)
    write("refinement",refined)
    observations=[]
    for k,v in visual.items():
        write("pixels_"+k,sensor_rows(v))
        for group,(a,b) in GROUPS.items():
            observations.append(dict(group=group,path=k,**summarize(v[a:b])))
    write("vision",observations)
    history=[]
    for stage in STAGES:
        for k,v in curves[stage].items():
            for g,(a,b) in GROUPS.items():
                for i in range(v.shape[-1]):
                    history.append(dict(stage=stage,path=k,group="miss" if g=="low" and stage=="FT10" else g,
                             frame=i if stage=="FT10" else 33+i,pos=float(v[a:b,:,i].mean())))
    for k,values in (("performance",speed(costs)),("trajectory",history),("timing",costs),
                     ("paired",comparisons),("gates",outcomes)):
        write(k,values)
    final=dict(trajectories=n,substeps=steps,unique=896,panel=digest(R/"panel.json"),lock=digest(R/"lock.json"),
             status={s:all(q["passed"] for q in outcomes if q["stage"]==s) for s in STAGES},
             violations=0,peak={s:max(q["residual"] for q in costs if q["stage"]==s) for s in STAGES},
             program=digest(W/"src/overview.py"),astra_calls=0)
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(final,f,indent=2,allow_nan=False)
        f.write("\n")
    print(final,flush=True)
    for q in outcomes:
        print(q,flush=True)


if __name__=="__main__":
    main()
