"""NumPy-only readout of immutable independent evaluations. Never constructs a predictor."""
import csv
import os
import hashlib
from pathlib import Path
import json
from statistics import median
import numpy as np
from design17 import ARMS,SOURCES,assignment,NJOB,SEEDS,LIMITS
from statistics17 import splits,contrast,decide,mean_stats,replacement

W,S=[Path(os.environ[k]) for k in ("W","S")]
R=W/"records"
OUT=R/"tables"
ROUNDING=[]
SEAL="9135b80b9fb79a205abd8f061a069ba79c5dafff52e93ce8a22aebc2c2fa48f4"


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


def save(stage,arm,z,names,layout):
    size=LIMITS[stage][-1]
    assert z.shape==(size,8,len(names)) and np.isfinite(z).all()
    parts=[(0,256),(256,size)] if stage!=17 else [(0,256),(256,512),(512,704)]
    for j,(a,b) in enumerate(parts):
        all_rows=np.column_stack((np.repeat(np.arange(a,b),8),np.tile(SEEDS,b-a),
                           np.repeat(layout[a:b],8),z[a:b].reshape((b-a)*8,-1)))
        f=OUT/f"R{stage}_{arm}_{j}.csv"
        with f.open("x",encoding="utf8",newline="") as stream:
            np.savetxt(stream,all_rows,delimiter=",",fmt="%.17g",header="scene,seed,layout,"+",".join(names),comments="")
        assert f.stat().st_size<2_500_000 and np.array_equal(all_rows,np.loadtxt(f,delimiter=",",skiprows=1))


def load(stage,panel):
    stages=(15,16) if stage==16 else (17,)
    n=LIMITS[stage][-1]
    block=32 if stage==16 else 64
    valid=np.zeros((n,8),dtype=bool)
    layout=np.full(n,-1,dtype=np.int64)
    vs,curves,names={},{},{}
    timing=[]
    receipts=[]
    count=steps=saved=0
    for j in range(NJOB[stage]):
        row=read(R/f"score/score{stage}_{j}.json")["result"]
        seed,blocks=assignment(stage,j)
        assert (row["stage"],row["index"],row["seed"],row["blocks"])==(stage,j,seed,list(blocks))
        assert row["panel"]==panel and row["name"]==f"repeat{stage}_{j}.npz"
        path=S/"stats"/row["name"]
        assert sha(path)==row["sha"] and len(row["logs"])==len(blocks)
        receipts.append((path,row["sha"]))
        with np.load(path,allow_pickle=False) as f:
            v={k:f[k] for k in f.files}
        for a in stages:
            if j==0:
                names[a]=v[f"columns{a}"].tolist()
                vs[a]={k:np.empty((n,8,len(names[a]))) for k in ARMS[a]}
                curves[a]={k:np.empty((n,8,64,3) if a==17 else (n,8,41)) for k in ARMS[a]}
            assert v[f"columns{a}"].tolist()==names[a]
        count+=row["work_units"]
        steps+=row["scored_steps"]
        saved+=row["saved_steps"]
        ix=SEEDS.index(seed)
        for i,idx in enumerate(blocks):
            g,start=SOURCES[stage][idx]
            meta=row["logs"][i]
            data=read(R/f"new/new{stage}_{idx}.json")["result"]
            assert meta["input_hash"]==data["source"]
            assert (meta["group"],meta["offset"],meta["batch"])==(g,start,idx)
            s=slice(idx*block,(idx+1)*block)
            t=slice(i*block,(i+1)*block)
            assert not valid[s,ix].any()
            valid[s,ix]=True
            if layout[s].min()>=0:
                np.testing.assert_array_equal(layout[s],v["layout"][t])
            layout[s]=v["layout"][t]
            for a in stages:
                for key in ARMS[a]:
                    vs[a][key][s,ix]=v[key][t]
                    curves[a][key][s,ix]=v["time_"+key][t]
            for key,cost in meta["paths"].items():
                assert cost["n"]==64 and cost.get("violations",0)==0 and cost.get("finite",True)
                timing.append(dict(source=stage,group=g,batch=idx,seed=seed,path=key,
                     seconds=cost["seconds"],gpu_ms=cost["gpu_ms"],peak=cost["peak"],
                     residual=cost.get("residual"),is_forward="residual" in cost))
            if stage==17:
                assert len(meta["info"])==4 and all(x["excess"]<=.001 for x in meta["info"].values())
    assert valid.all() and layout.min()>=0
    assert sum(64*int(q["is_forward"]) for q in timing)==count
    assert steps+saved==8*len(SOURCES[stage])*64*(20*160 if stage==16 else 1024)
    for a in stages:
        for k in ARMS[a]:
            x,z=vs[a][k],curves[a][k]
            assert np.isfinite(x).all() and np.isfinite(z).all()
            col=lambda name:x[...,names[a].index(name)]
            if a==15:
                np.testing.assert_allclose(z[:,:,25:].mean(-1),col("shape"),rtol=1.e-9,atol=1.e-10)
                assert ((col("active")>=0)&(col("active")<=1)).all()
            if a==16:
                np.testing.assert_allclose(z[:,:,-1],col("pos"),atol=1.e-9)
                assert (col("etp")+col("efn")==col("missing")).all()
            if a==17:
                prior_force,new,lost=z.transpose(3,0,1,2)
                np.testing.assert_allclose(lost.mean(-1),col("support_cost"),atol=1.e-7)
                np.testing.assert_allclose((prior_force+new).sum(-1)*.03,col("leakage"),atol=2.e-4,rtol=2.e-6)
                # Positive FP32 sums are reduced once as [B,T,E] and once as [B,E].
                # Keep the original endpoint column for all decisions and preserve both values.
                old=col("lost255")
                endpoint=lost[...,-1]
                gap=abs(endpoint-old)
                ulps=gap/np.spacing(old.astype("float32")).astype(float)
                np.testing.assert_allclose(endpoint,old,rtol=1.e-5,atol=1.e-5)  # same as locked metrics17.py
                assert (ulps<=8).all() and not np.any((old==0.)!=(endpoint==0.))
                ROUNDING.append(dict(path=k,n=int(old.size),outside_old=int((gap>1e-5+1e-7*abs(old)).sum()),
                        delta=float(gap.max()),relative=float((gap/np.maximum(1.,abs(old))).max()),
                        ulps=float(ulps.max()),above4=int((ulps>4).sum())))
                np.testing.assert_allclose(prior_force[...,-1]+new[...,-1],col("drag255"),rtol=1.e-5,atol=1.e-5)
                assert max(abs(col(q)).max() for q in ("closure","kin_closure"))<=2.e-6
    return {a:(vs[a],curves[a],names[a],layout) for a in stages},timing,receipts,dict(
           paths=count,steps=steps,saved=saved,max_residual=max(r["residual"] for r in timing if r["is_forward"]))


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
    computed={}
    for kind in (16,17):
        data,logs,docs,usage=load(kind,sha(R/"panel.json"))
        computed.update(data)
        timing+=logs
        files+=docs
        totals[kind]=usage
    outputs={}
    scores=[]
    gates=[]
    traces=[]
    costs=[]
    for source in (16,17):
        for key in sorted(set(q["path"] for q in timing if q["source"]==source)):
            z=[q for q in timing if q["source"]==source and q["path"]==key]
            t=[v["seconds"] for v in z]
            costs.append(dict(source=source,path=key,batches=len(t),batch=64,median=median(t),
                         p95=float(np.quantile(t,.95)),rate=len(t)*64/sum(t),peak=max(x["peak"] for x in z)))
    for stage,(methods,curves,names,ids) in computed.items():
        rows=[]
        by_seed=[]
        for key,z in methods.items():
            for g,(a,b) in splits(stage).items():
                rows.append(mean_stats(stage,g,key,z[a:b],names))
                for i,seed in enumerate(SEEDS):
                    by_seed.append(dict(seed=seed,**mean_stats(stage,g,key,z[a:b,i:i+1],names)))
                for i,u in enumerate(curves[key][a:b].mean((0,1))):
                    fields=(dict(shape=u) if stage==15 else dict(pos=u) if stage==16 else
                              dict(before=u[0],after=u[1],lost=u[2]))
                    traces.append(dict(stage=stage,path=key,group=g,step=i+192 if stage==17 else i*4,
                                  **{name:fields.get(name) for name in ("shape","pos","before","after","lost")}))
        contrasts=contrast(stage,"main",methods,names)+contrast(stage,"stress",methods,names)
        decisions=decide(stage,rows,contrasts)
        scores+=contrasts
        gates+=decisions
        outputs[f"metrics_R{stage}"]=rows
        outputs[f"seeds_R{stage}"]=by_seed
    for q in gates:
        print("GATE",q,flush=True)
    promotion=replacement(outputs["metrics_R16"])
    summary=dict(lock=SEAL,panel=sha(R/"panel.json"),independent=1152,worlds=1600,stages=totals,
                  trajectories=sum(t["paths"] for t in totals.values()),substeps=sum(t["steps"] for t in totals.values()),
                  saved_steps=sum(t["saved"] for t in totals.values()),nominal_assays=10752,actual_assays=2688,
                  assay_steps=96,violations=0,astra_calls=0,program=sha(Path(__file__)),replacement=promotion)
    assert summary["trajectories"]==124928 and summary["substeps"]==17104896
    keys={str(f.relative_to(S)):h for f,h in files}
    assert len(keys)==len(files)==171
    inv=dict(files=keys,bytes=sum(f.stat().st_size for f,h in files),panel=sha(R/"panel.json"),program=sha(Path(__file__)))
    OUT.mkdir()
    for stage,(methods,curves,names,ids) in computed.items():
        for key,z in methods.items():
            save(stage,key,z,names,ids)
    outputs.update(reduction=ROUNDING,gates=gates,paired=scores,trajectory=traces,performance=costs,timing=timing)
    for k,v in outputs.items():
        write(k,v)
    for k,obj in (("summary",summary),("inventory",inv)):
        with (OUT/(k+".json")).open("x",encoding="utf8") as f:
            json.dump(obj,f,indent=2,allow_nan=False,sort_keys=True)
            f.write("\n")
    print("EXPORTED",summary,inv["bytes"],flush=True)


if __name__=="__main__":
    export()
