"""Export locked predictions as auditable case metrics. No imports from models or a test generator."""
import csv
import os
from pathlib import Path
from statistics import median
import json
import hashlib
from collections import Counter
import numpy as np
from plan17 import SEEDS,ARMS,SOURCES,assignment,STEPS,jobs
from paired17 import contrast,decide,mean_stats,SECTIONS

W=Path(os.environ["W"])
S=Path(os.environ["S"])
R=W/"records"
OUT=R/"tables"
SEAL="e3c39c575fa8527e48e970d8a21b93937c6a523b6f60d9b4a12fb7474d6b462f"


ROUNDING=[]


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def sha(f):
    h=hashlib.sha256()
    with f.open("rb") as fp:
        for chunk in iter(lambda:fp.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def write(name,items):
    path=OUT/(name+".csv")
    with path.open("x",encoding="utf8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(items)
    assert 0<path.stat().st_size<2_500_000,path


def save_metrics(stage,arm,values,names,ids):
    assert len(values)==len(ids)==448 and len(names)==len(set(names))
    assert values.shape==(448,8,len(names)) and np.isfinite(values).all()
    for name,a,b in (("primary",0,256),("controls",256,448)):
        contents=np.column_stack((np.repeat(np.arange(a,b),8),np.tile(SEEDS,b-a),np.repeat(ids[a:b],8),
                                values[a:b].reshape((b-a)*8,-1)))
        file=OUT/f"FT{stage}_{arm}_{name}.csv"
        with file.open("x",encoding="utf8",newline="") as stream:
            np.savetxt(stream,contents,delimiter=",",fmt="%.17g",header="scene,seed,layout,"+",".join(names),comments="")
        assert file.stat().st_size<2_500_000 and np.array_equal(contents,np.loadtxt(file,delimiter=",",skiprows=1))


def load(stage,panel,sharing):
    inverse=stage==16
    block=32 if inverse else 64
    layouts=np.full(448,-1,dtype=np.int64)
    valid=np.zeros((448,8),dtype=bool)
    values={}
    curves={}
    detail={}
    timing=[]
    measures=[]
    receipts=[]
    totals=steps=saved=probes=0
    for j in range(32 if inverse else 16):
        r=read(R/f"score/score{stage}_{j}.json")["result"]
        seed,batches=assignment(stage,j)
        assert (r["stage"],r["seed"],r["index"])==(stage,seed,j) and r["blocks"]==list(batches)
        assert r["panel"]==panel and r["name"]==f"field{stage}_{j}.npz"
        path=S/"stats"/r["name"]
        assert sha(path)==r["sha"] and len(batches)==len(r["logs"])
        receipts.append((path,r["sha"]))
        totals+=r["work_units"]
        steps+=r["scored_steps"]
        probes+=r["nominal_probes"]
        saved+=r["saved_steps"]
        with np.load(path,allow_pickle=False) as f:
            d={k:f[k] for k in f.files}
        if j==0:
            names=d["columns"].tolist()
            for a in ARMS[stage]:
                values[a]=np.empty((448,8,len(names)))
                curves[a]=np.empty((448,8,33 if stage==17 else 41))
                if not inverse:
                    detail[a]=np.empty((448,8,41) if stage==15 else (448,8,64,3))
        assert names==d["columns"].tolist()
        for local,i in enumerate(batches):
            log=r["logs"][local]
            g,start=SOURCES[stage][i]
            assert (log["batch"],log["group"],log["offset"])==(i,g,start)
            assert log["input_hash"]==read(R/f"new/new{stage}_{i}.json")["result"]["source"]
            assert set(log["paths"])==set(ARMS[stage])
            src=slice(local*block,(local+1)*block)
            dest=slice(i*block,(i+1)*block)
            col=(dest,seed-101)
            assert not valid[col].any()
            valid[col]=True
            if seed==101:
                layouts[dest]=d["layout"][src]
            assert np.array_equal(layouts[dest],d["layout"][src])
            if stage==15:
                q=log["feedback"]
                assert q["log_match"] and q["prefix"]
                measures.append(dict(stage=15,seed=seed,group=g,batch=i,**q))
            if inverse:
                assert log["feedback"]["pairs"]==block and log["feedback"]["received"]>=0.
            for seq,(key,v) in enumerate(log["paths"].items()):
                values[key][col]=d[key][src]
                curves[key][col]=d["curve_"+key][src]
                if key in detail:
                    detail[key][col]=d["extra_"+key][src]
                assert not v["violations"] and v["finite"] and v["n"]==64
                assert v["residual"]<=(2.e-5 if stage!=17 else 32*np.finfo(np.float32).eps)
                # The attributed per-method upper cost includes its full common input processing.
                shared=0.
                if stage==17 and sharing["share17"] and not key.endswith("_HR"):
                    shared=log["feedback"]["prefix_"+key.split("_")[0]]["seconds"]
                if inverse and key not in ("intact","prior","prior_live","oracle"):
                    shared=log["feedback"]["nominal"]["seconds"]
                timing.append(dict(stage=stage,path=key,seed=seed,batch=i,group=g,seq=seq,
                            direct_s=v["seconds"],common_s=shared,standalone_s=shared+v["seconds"],
                            gpu_ms=v["gpu_ms"],post_s=v["post_s"],peak=v["peak"],residual=v["residual"]))
    assert valid.all() and layouts.min()>=0
    assert totals==64*len(timing) and steps+saved==totals*STEPS[stage]
    for arm in ARMS[stage]:
        x=values[arm]
        field=lambda k:x[...,names.index(k)]
        assert np.isfinite(x).all() and np.isfinite(curves[arm]).all()
        np.testing.assert_allclose(curves[arm][:,:,-1],field("pos"),atol=1e-9)
        if stage==15:
            assert np.isfinite(detail[arm]).all()
            np.testing.assert_allclose(detail[arm][...,25:].mean(-1),field("shape"),atol=1e-9)
            np.testing.assert_allclose(detail[arm][...,24],field("stop_shape"),atol=1e-9)
        if stage==16:
            assert (field("etp")+field("efn")==field("missing")).all()
            assert (field("missing")<=227).all()
        if stage==17:
            older,newer,lost=detail[arm].transpose(3,0,1,2)
            assert np.isfinite(detail[arm]).all()
            np.testing.assert_allclose(lost.mean(-1),field("support_cost"),atol=1e-7)
            np.testing.assert_allclose((older+newer).sum(-1)*.03,field("leakage"),atol=2.e-4,rtol=2e-6)
            # Positive FP32 sums are reduced once as [B,T,E] and once as [B,E].
            # Keep the original endpoint column for all decisions and preserve both values.
            old=field("lost255")
            endpoint=lost[...,-1]
            gap=abs(endpoint-old)
            ulps=gap/np.spacing(old.astype("float32")).astype(float)
            np.testing.assert_allclose(endpoint,old,rtol=1.e-5,atol=1.e-5)  # same as locked metrics17.py
            assert (ulps<=8).all() and not np.any((old==0.)!=(endpoint==0.))
            ROUNDING.append(dict(path=arm,n=int(old.size),outside_old=int((gap>1e-5+1e-7*abs(old)).sum()),
                    delta=float(gap.max()),relative=float((gap/np.maximum(1.,abs(old))).max()),
                    ulps=float(ulps.max()),above4=int((ulps>4).sum())))
            for k in ("kin_closure","closure"):
                assert abs(field(k)).max()<=2.e-6
    if stage==15:
        assert np.array_equal(curves["log"],curves["body"])
    return names,values,curves,layouts,detail,timing,measures,receipts,dict(paths=totals,steps=steps,saved=saved,
                            probes=probes,max_residual=max(q["residual"] for q in timing))

def export():
    assert sha(R/"lock.json")==SEAL
    lock=read(R/"lock.json")
    for k,h in lock["programs"].items():
        assert sha(W/k)==h,k
    panel=read(R/"panel.json")
    assert panel["lock"]==SEAL
    q=read(R/"score/queue.json")
    assert len(q["jobs"])==64 and all(x["status"]=="done" for x in q["jobs"]) and not any(q["codes"].values())
    assert q["registered"]>panel["at"]
    files=[]
    for top,items in (("models",lock["weights"]),("work",read(R/"strategy.json")["features"]),
                      ("data",{k:v["sha"] for k,v in panel["files"].items()})):
        for key,h in items.items():
            f=S/top/key
            assert sha(f)==h
            files.append((f,h))
    totals={}
    timing=[]
    feedback=[]
    history=[]
    shape=[]
    pulses={"X":[],"XB":[]}
    scores=[]
    costs=[]
    checks=[]
    payload={}
    for stage in ARMS:
        names,methods,lines,ids,extra,clock,stop,originals,usage=load(stage,sha(R/"panel.json"),lock["policy"])
        files.extend(originals)
        totals[stage]=usage
        timing.extend(clock)
        feedback.extend(stop)
        rows=[]
        by_seed=[]
        for k,v in methods.items():
            for g,(lo,hi) in SECTIONS.items():
                rows.append(mean_stats(stage,g,k,v[lo:hi],names))
                for i,seed in enumerate(SEEDS):
                    by_seed.append(dict(seed=seed,**mean_stats(stage,g,k,v[lo:hi,i:i+1],names)))
                    if stage==17:
                        curve=extra[k][lo:hi,i].mean(0)
                        for j,t in enumerate(curve):
                            pulses[k.split("_")[0]].append(dict(path=k,group=g,seed=seed,step=192+j,
                                                    before=t[0],after=t[1],lost=t[2]))
                for i,u in enumerate(lines[k][lo:hi].mean((0,1))):
                    history.append(dict(stage=stage,path=k,group=g,frame=i+(32 if stage==17 else 0),pos=float(u)))
                if stage==15:
                    for i,u in enumerate(extra[k][lo:hi].mean((0,1))):
                        shape.append(dict(path=k,group=g,frame=i,shape=float(u)))
            subset=[v for v in clock if v["path"]==k and v["group"]=="main"]
            times=[a["standalone_s"] for a in subset]
            costs.append(dict(stage=stage,path=k,batches=len(subset),cases=64*len(subset),median=median(times),
                p95=float(np.quantile(times,.95)),rate=64*len(times)/sum(times),
                direct=median(a["direct_s"] for a in subset),common=median(a["common_s"] for a in subset),
                peak=max(a["peak"] for a in subset),gpu_ms=median(a["gpu_ms"] for a in subset)))
        contrasts=contrast(stage,"main",methods,names)+contrast(stage,"stress",methods,names)
        gates=decide(stage,rows,contrasts)
        checks.extend(gates)
        scores.extend(contrasts)
        payload[stage]=(rows,by_seed,methods,names,ids)
        for o in gates:
            print("GATE",o,flush=True)
    data=dict(lock=SEAL,panel=sha(R/"panel.json"),independent=1344,worlds=1792,stages=totals,
        trajectories=sum(v["paths"] for v in totals.values()),substeps=sum(v["steps"] for v in totals.values()),
        saved_steps=sum(v["saved"] for v in totals.values()),nominal_assays=totals[16]["probes"],
        actual_assays=2688,assay_steps=96,violations=0,astra_calls=0,program=sha(Path(__file__)))
    assert data["trajectories"]==193536 and data["substeps"]+data["saved_steps"]==28672000
    keys={str(f.relative_to(S)):h for f,h in files}
    assert len(keys)==len(files)==241
    inv=dict(files=keys,bytes=sum(f.stat().st_size for f,h in files),panel=sha(R/"panel.json"),program=sha(Path(__file__)))
    OUT.mkdir()
    for stage,(rows,by_seed,methods,names,ids) in payload.items():
        for k,v in methods.items():
            save_metrics(stage,k,v,names,ids)
        write(f"metrics_FT{stage}",rows)
        write(f"seeds_FT{stage}",by_seed)
    for k,q in (("reduction",ROUNDING),("gates",checks),("paired",scores),("performance",costs),("timing",timing),("feedback",feedback),
                ("trajectory",history),("shape",shape),("pulse_X",pulses["X"]),("pulse_XB",pulses["XB"])):
        write(k,q)
    for k,obj in (("summary",data),("inventory",inv)):
        with (OUT/(k+".json")).open("x",encoding="utf8") as f:
            json.dump(obj,f,indent=2,allow_nan=False,sort_keys=True)
            f.write("\n")
    print("EXPORTED",data,inv["bytes"],flush=True)


if __name__=="__main__":
    export()
