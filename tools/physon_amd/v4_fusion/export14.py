"""Export locked predictions as auditable case metrics. No imports from models or a test generator."""
import csv
import os
from pathlib import Path
from statistics import median
import json
import hashlib
from collections import Counter
import numpy as np
from plan14 import SEEDS,ARMS,SOURCES,assignment,EXP,schedule_jobs
from statistics14 import estimate,gates,summary,SECTIONS

W=Path(os.environ["W"])
S=Path(os.environ["S"])
R=W/"records"
OUT=R/"tables"
SEAL="e19295862d82ff3edf1fa86cbd97c5e421fc46c469d9ec3bd3b44122156e62ba"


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


def load(stage,panel):
    combined=stage==14
    block=16 if combined else 64
    layout=np.full(448,-1,dtype=np.int64)
    cb=np.zeros((448,8),dtype=np.int64)
    values={}
    curves={}
    timeline={}
    timing=[]
    feedback=[]
    originals=[]
    init=0
    count=steps=0
    for idx in range(32 if combined else 16):
        key=f"score{stage}_{idx}"
        m=read(R/"score"/(key+".json"))["result"]
        seed,batches=assignment(stage,idx)
        assert seed==m["seed"] and m["blocks"]==list(batches) and stage==m["stage"]
        assert m["panel"]==panel and m["name"]==f"s{stage}_{idx}.npz"
        f=S/"stats"/m["name"]
        assert sha(f)==m["sha"]
        count+=m["work_units"]
        steps+=m["scored_steps"]
        originals.append((f,m["sha"]))
        with np.load(f,allow_pickle=False) as stream:
            raw={k:stream[k] for k in stream.files}
        if not idx:
            names=raw["columns"].tolist()
            for k in ARMS[stage]:
                values[k]=np.empty((448,8,len(names)),dtype=np.float64)
                curves[k]=np.empty((448,8,33 if stage<=12 else 41),dtype=np.float64)
            if combined:
                timeline={k[5:]:np.empty((448,8,8,4),dtype=np.float64) for k in raw if k.startswith("time_")}
                assert len(timeline)==6
        assert raw["columns"].tolist()==names
        assert len(m["logs"])==len(batches)
        for offset,j in enumerate(batches):
            entry=m["logs"][offset]
            source=11 if stage==12 else stage
            g,o=SOURCES[source][j]
            assert (entry["batch"],entry["group"],entry["offset"])==(j,g,o)
            if stage!=11:
                z=read(R/f"new/source{source}_{j}.json")["result"]
                assert entry["input_hash"]==z["sensor"]
            t=slice(j*block,(j+1)*block)
            k=slice(offset*block,(offset+1)*block)
            column=(t,seed-101)
            if seed==101:
                layout[t]=raw["layout"][k]
            assert np.array_equal(layout[t],raw["layout"][k])
            cb[column]+=1
            for arm in ARMS[stage]:
                values[arm][column]=raw[arm][k]
                curves[arm][column]=raw["curve_"+arm][k]
            if stage==13:
                for arm,item in entry["feedback"].items():
                    feedback.append(dict(phase=g,batch=j,seed=seed,baseline=arm,**item))
            if combined:
                for label in timeline:
                    timeline[label][column]=raw["time_"+label][k]
                assert set(entry["paths"])=={"known","biased","joint"}
            else:
                assert set(entry["paths"])==set(ARMS[stage])
            for ordinal,(label,r) in enumerate(entry["paths"].items()):
                assert r["n"]==64 and r["finite"] and not r["violations"]
                assert r["residual"]<=(32.*np.finfo(np.float32).eps if stage<=12 else 2.e-5)
                timing.append(dict(stage=stage,path=label,seed=seed,batch=j,group=g,order=ordinal,
                                   seconds=r["seconds"],gpu_ms=r["gpu_ms"],peak=r["peak"],rates=r["rate"],
                                   residual=r["residual"],post_s=r["post_s"],worlds=r.get("worlds",64)))
    assert (cb==1).all() and (layout>=0).all()
    assert count==sum(a["worlds"] for a in timing) and steps==count*EXP[stage]
    for arm in ARMS[stage]:
        v=values[arm]
        d=curves[arm]
        assert np.isfinite(d).all() and np.isfinite(v).all()
        np.testing.assert_allclose(d[:,:,-1],v[...,0],atol=1.e-9)
        if stage<=12:
            for ix,key in ((16,"post48"),(20,"pos4"),(24,"pos8")):
                np.testing.assert_allclose(d[:,:,ix],v[...,names.index(key)],atol=1.e-9)
        else:
            for ix,key in ((24,"stop"),(8,"motion"),(14,"recovery"),(32,"mid")):
                np.testing.assert_allclose(d[:,:,ix],v[...,names.index(key)],atol=1.e-9)
        if stage==11:
            np.testing.assert_allclose(v[...,names.index("earlier")]+v[...,names.index("later")],
                                       v[...,names.index("drag255")],atol=5e-5,rtol=1e-5)
            assert max(abs(v[...,names.index(k)]).max() for k in ("closure","kin_closure"))<2.e-6
        if stage==12:
            assert np.array_equal(v[...,names.index("accepted")],v[...,names.index("count")])
        if stage==14:
            assert np.isfinite(timeline["joint"]).all()
    if stage==13:
        assert np.array_equal(curves["open"],curves["log"])
    if stage==14:
        for k in ("known","biased","joint"):
            label="learned" if k=="known" else k
            for i,name in enumerate(("material","link","joint")):
                np.testing.assert_allclose(values[label][...,names.index(name)],timeline[k][:,:,-1,i],atol=2.e-7)
    return names,values,curves,timeline,layout,timing,feedback,originals,count,steps

def export():
    assert sha(R/"lock.json")==SEAL
    lock=read(R/"lock.json")
    for name,h in lock["programs"].items():
        assert sha(W/name)==h
    panel=read(R/"panel.json")
    hashsum=sha(R/"panel.json")
    assert panel["lock"]==SEAL
    queue=read(R/"score/queue.json")
    assert len(queue["jobs"])==80 and not any(queue["codes"].values())
    assert all(j["status"]=="done" for j in queue["jobs"])
    assert queue["registered"]>panel["at"]
    evidence=[]
    for key,meta in panel["files"].items():
        evidence.append((S/"data"/key,meta["sha"]))
    for kind,items in (("models",lock["weights"]),("work",read(R/"strategy.json")["cache"])):
        evidence.extend((S/kind/key,h) for key,h in items.items())
    for f,h in evidence:
        assert sha(f)==h
    output={}
    timeline=[]
    time=[]
    feedback=[]
    tests=[]
    intervals=[]
    speed=[]
    history=[]
    totals={}
    coords=None
    for stage in (11,12,13,14):
        names,measure,lines,posterior,layout,timing,changed,raw,n,steps=load(stage,hashsum)
        if stage==11:
            coords=layout.copy()
        if stage==12:
            assert np.array_equal(coords,layout)
        evidence.extend(raw)
        rows=[]
        by_seed=[]
        for arm,values in measure.items():
            for g,(a,b) in SECTIONS.items():
                x=values[a:b]
                rows.append(summary(stage,g,arm,x,names))
                for j,seed in enumerate(SEEDS):
                    by_seed.append(dict(seed=seed,**summary(stage,g,arm,x[:,j:j+1],names)))
                for j,value in enumerate(lines[arm][a:b].mean((0,1))):
                    history.append(dict(stage=stage,group=g,path=arm,frame=j+(32 if stage<=12 else 0),pos=float(value)))
        for arm,v in posterior.items():
            for g,(a,b) in SECTIONS.items():
                for i,step in enumerate((8,20,32,44,56,68,80,96)):
                    for j,seed in enumerate(SEEDS):
                        u=v[a:b,j,i].mean(0)
                        timeline.append(dict(path=arm,group=g,seed=seed,step=step,
                                      material=u[0],link=u[1],joint=u[2],confidence=u[3]))
        for arm in sorted(set(k["path"] for k in timing)):
            batch=[q for q in timing if q["path"]==arm and q["group"]=="main"]
            sec=[k["seconds"] for k in batch]
            worlds=sum(k["worlds"] for k in batch)
            trials=64*len(batch)
            speed.append(dict(stage=stage,path=arm,batches=len(batch),cases=trials,worlds=worlds,median=median(sec),
                          p95=float(np.quantile(sec,.95)),rate=trials/sum(sec),
                          peak=max(k["peak"] for k in batch),gpu_ms=median(k["gpu_ms"] for k in batch)))
        pair=estimate(stage,"main",measure,names)+estimate(stage,"stress",measure,names)
        stage_result=gates(stage,rows,pair)
        time.extend(timing)
        feedback.extend(changed)
        intervals.extend(pair)
        tests.extend(stage_result)
        totals[stage]=dict(rollouts=n,steps=steps,max_residual=max(t["residual"] for t in timing))
        output[stage]=(rows,by_seed,measure,names,layout)
        for v in stage_result:
            print("DECISION",v,flush=True)
    meta=dict(lock=SEAL,panel=hashsum,independent=1344,worlds=2688,
              trajectories=sum(v["rollouts"] for v in totals.values()),substeps=sum(v["steps"] for v in totals.values()),
              violations=0,astra_calls=0,stages=totals,program=sha(Path(__file__)))
    assert meta["trajectories"]==211456 and meta["substeps"]==31080448
    ids={str(p.relative_to(S)):h for p,h in evidence}
    assert len(ids)==len(evidence)==213
    inv=dict(files=ids,bytes=sum(p.stat().st_size for p,_ in evidence),panel=hashsum,program=sha(Path(__file__)))
    OUT.mkdir()
    for stage,(rows,perseed,measure,names,layout) in output.items():
        for arm,v in measure.items():
            save_metrics(stage,arm,v,names,layout)
        write(f"metrics_FT{stage}",rows)
        write(f"seeds_FT{stage}",perseed)
    for key,items in (("gates",tests),("paired",intervals),("timing",time),("performance",speed),
                      ("timeline",timeline),("trajectory",history),("feedback",feedback)):
        write(key,items)
    for name,data in (("summary",meta),("inventory",inv)):
        with (OUT/(name+".json")).open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
    print("EXPORT",meta,inv["bytes"],flush=True)


if __name__=="__main__":
    export()
