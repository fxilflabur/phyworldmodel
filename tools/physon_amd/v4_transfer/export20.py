"""CPU-only audit and exact round-trip export of the locked panel, without any training imports."""
import csv
import hashlib
import os
import json
from pathlib import Path
import numpy as np
from layout20 import SHARDS,METHODS,GROUPS,span,size,assignment,SEEDS,ACTIONS
from stats20 import summarize

SEAL="61cd96812e07ff77bb7abdf729083ee6d5e35325c57161eef88970f5611c84f5"
W=Path(os.environ["W"])
S=Path(os.environ["S"])
R=W/"records"
OUT=R/"tables"


def sha(f):
    h=hashlib.sha256()
    with Path(f).open("rb") as fp:
        for b in iter(lambda:fp.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def read(f):
    return json.loads(Path(f).read_text(encoding="utf8"))


def write(f,rows):
    with (OUT/(f+".csv")).open("x",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    assert (OUT/(f+".csv")).stat().st_size<2_500_000,f


def load(part):
    block=64 if part=="P" else 32
    n=sum(GROUPS[part].values())
    areas=(part,"V") if part=="B" else (part,)
    names,streams,series,extra={},{},{},{}
    ids=np.full(n,-1,dtype=np.int32)
    seen=np.zeros((n,8),bool)
    raw=[]
    timing=[]
    counts=steps=saved=0
    times=[]
    prefix_hash=sha(R/"panel.json")
    for job in range(size(part)):
        r=read(R/f"score/score{part}_{job}.json")["result"]
        seed,batches=assignment(part,job)
        assert (r["part"],r["index"],r["seed"],r["blocks"])==(part,job,seed,batches)
        assert r["panel"]==prefix_hash and len(batches)==len(r["logs"])
        assert r["name"]==f"transfer{part}_{job}.npz"
        f=S/"stats"/r["name"]
        assert sha(f)==r["sha"]
        raw.append((f,r["sha"]))
        counts+=r["work_units"]
        steps+=r["scored_steps"]
        saved+=r["saved_steps"]
        assert all(r[s]==sum(v[k] for v in r["logs"])*64 for s,k in
                   (("work_units","forecast"),("scored_steps","steps"),("saved_steps","saved")))
        with np.load(f,allow_pickle=False) as fp:
            data={k:fp[k] for k in fp.files}
        idx=seed-101
        for key in areas:
            cols=data["volume_columns" if key=="V" else "columns"].tolist()
            if key=="A":
                # Legacy score3 reports premature breaks, while motion_metrics appends an early
                # trigger indicator. Keep both raw columns unchanged and distinguish their headers.
                assert len(cols)==48 and [i for i,k in enumerate(cols) if k=="early"]==[15,40]
                assert cols[14:17]==["fm","early","true_events"] and cols[39:42]==["ever","early","by_two"]
                cols[15]="premature_breaks"
            if not job:
                names[key]=cols
                assert len(cols)==len(set(cols))
                streams[key]={k:np.empty((n,8,len(cols))) for k in METHODS[key]}
            assert names[key]==cols
        if not job:
            for k,a in data.items():
                if k.startswith("curve_"):
                    series[k[6:]]=np.empty((n,8,*a.shape[1:]))
                if k.startswith("diagnostic_"):
                    extra[k[11:]]=np.empty((n,8,*a.shape[1:]))
        for i,(j,row) in enumerate(zip(batches,r["logs"])):
            g,b=SHARDS[part][j]
            info=read(R/f"new/new{part}_{j}.json")["result"]
            assert (row["block"],row["group"],row["j"],row["input_hash"])==(j,g,b,info["input_hash"])
            s=slice(block*j,block*(j+1))
            t=slice(block*i,block*(i+1))
            if ids[s].min()>=0:
                np.testing.assert_array_equal(ids[s],data["layout"][t])
            ids[s]=data["layout"][t]
            assert not seen[s,idx].any()
            seen[s,idx]=True
            for area in areas:
                for k in METHODS[area]:
                    streams[area][k][s,idx]=data[k][t]
            for k in series:
                series[k][s,idx]=data["curve_"+k][t]
            for k in extra:
                extra[k][s,idx]=data["diagnostic_"+k][t]
            times.append(dict(part=part,seed=seed,batch=j,group=g,paths=row["forecast"],steps=row["steps"],
                             retrieval=row["read_s"],sensors=row["sensor_s"],elapsed=row["seconds"]))
            for k,z in row["paths"].items():
                if "reuse" in z:
                    assert z["reuse"].split("_")[0]==k.split("_")[0]
                    continue
                assert z.get("finite",True) and z.get("excess",0.)<=.001
                timing.append(dict(part=part,group=g,path=k,batch=j,seed=seed,n=z["n"],seconds=z["seconds"],
                  ms=z["gpu_ms"],peak=z["peak"],residual=z.get("residual",0.),excess=z.get("excess",0.)))
    assert seen.all() and ids.min()>=0
    for area in areas:
        for k,a in streams[area].items():
            assert np.isfinite(a).all()
            q=lambda name:a[...,names[area].index(name)]
            if area=="A":
                np.testing.assert_allclose(series[k][:,:,25:].mean(2),q("shape"),atol=1.e-10)
                assert (q("by_two")<=q("found")).all() and (q("immediate")<=q("by_two")).all()
            if area=="B":
                assert (q("etp")+q("efn")==q("missing")).all()
                np.testing.assert_allclose(q("pos"),np.mean([q(v+"_pos") for v in ACTIONS[1:]],0))
                for v in ACTIONS:
                    np.testing.assert_allclose(series[k+"_"+v][:,:,-1],q(v+"_pos"),atol=1.e-9)
            if area=="P":
                old,new,lost=series[k].transpose(3,0,1,2)
                np.testing.assert_allclose(lost.mean(-1),q("support_cost"),atol=1.e-7)
                np.testing.assert_allclose((old+new).sum(-1)*.03,q("leakage"),atol=2.e-4,rtol=2.e-6)
                end=q("lost255")
                np.testing.assert_allclose(lost[:,:,-1],end,atol=1.e-5,rtol=1.e-5)
                diff=abs(lost[:,:,-1]-end)/np.spacing(end.astype("float32")).astype(float)
                assert diff.max()<=8 and not ((lost[:,:,-1]==0.)!=(end==0.)).any()
                assert max(abs(q(c)).max() for c in ("closure","kin_closure"))<=2.e-6
            if area=="V":
                z=series[k][:,:,96:]
                np.testing.assert_allclose(z[:,:,:,:3].sum((2,3))*.01,q("leakage"),atol=1.e-8)
                np.testing.assert_allclose(z[:,:,:,3].mean(2),q("support"),atol=1.e-8)
                np.testing.assert_allclose(.5*(q("twin0")+q("twin1")),q("support"),atol=1.e-9)
                assert (q("hard")<=q("support")+1.e-7).all()
    if part=="P":
        assert counts==n*8*10 and steps==n*8*768 and saved==n*8*512
    else:
        assert counts*160==steps
        assert steps+saved==n*2*8*160*(17 if part=="A" else 26)
    return dict(names=names,streams=streams,series=series,extra=extra,ids=ids,timing=timing,batches=times,files=raw,
          counts=dict(trajectories=counts,steps=steps,saved=saved,max_residual=max(z["residual"] for z in timing)))


def save_cases(part,methods,names,identifiers):
    out=OUT/part
    out.mkdir()
    block=32 if part=="B" else 128
    n=len(identifiers)
    # No exact unpublished disturbance time or hidden reference field goes to the Git records.
    for k,z in methods.items():
        for a in range(0,n,block):
            b=min(a+block,n)
            f=out/f"{k}_{a:04d}.csv"
            values=np.column_stack((np.repeat(np.arange(a,b),8),np.tile(SEEDS,b-a),np.repeat(identifiers[a:b],8),
                        z[a:b].reshape((b-a)*8,-1)))
            with f.open("x",encoding="utf8",newline="") as fp:
                np.savetxt(fp,values,delimiter=",",header="scene,seed,stratum,"+",".join(names),fmt="%.17g",comments="")
            assert f.stat().st_size<2_500_000 and np.array_equal(values,np.loadtxt(f,delimiter=",",skiprows=1))


def export():
    assert sha(R/"lock.json")==SEAL
    lock=read(R/"lock.json")
    for k,h in lock["programs"].items():
        assert sha(W/k)==h,k
    sig=sha(R/"panel.json")
    panel=read(R/"panel.json")
    assert panel["lock"]==SEAL and sig=="704861f03ce1a58f3a7cb8e6cf65cd1fbc5a450db85c297cb502ceb24c98250c"
    q=read(R/"score/queue.json")
    assert q["registered"]>panel["at"] and len(q["jobs"])==256
    assert all(t["status"]=="done" for t in q["jobs"]) and not any(q["codes"].values())
    files=[]
    strategy=read(R/"strategy.json")
    assert sha(R/"strategy.json")==lock["strategy"]
    for key,records in (("models",lock["weights"]),("work",strategy["features"]),
                        ("data",{k:v["sha"] for k,v in panel["files"].items()})):
        for k,h in records.items():
            f=S/key/k
            assert sha(f)==h
            files.append((f,h))
    gathered={}
    history=[]
    groups=[]
    total={}
    scored=[]
    comparisons=[]
    control=[]
    latencies=[]
    detail=[]
    diagnostics=[]
    for part in "ABP":
        data=load(part)
        files.extend(data["files"])
        total[part]=data["counts"]
        latencies+=data["timing"]
        detail+=data["batches"]
        for sec,streams in data["streams"].items():
            names=data["names"][sec]
            if sec=="A":
                k=names.index("observed_onset")
                streams={t:np.delete(z,k,axis=2) for t,z in streams.items()}
                names=names[:k]+names[k+1:]
            rows,seeds,pairs,gates=summarize(sec,streams,names)
            for q in gates:
                print("DECISION",q,flush=True)
            gathered[sec]=(streams,names,data["ids"],rows,seeds)
            scored+=gates
            comparisons+=pairs
        for g in GROUPS[part]:
            a,b=span(part,g)
            for key,curve in data["series"].items():
                x=curve[a:b].mean((0,1))
                for t,v in enumerate(x):
                    if part=="P":
                        step=192+t
                        row=dict(old=v[0],recent=v[1],lost=v[2])
                        area="P"
                    elif x.ndim==2:
                        step=t
                        row=dict(initial=v[0],old=v[1],recent=v[2],lost=v[3])
                        area="V"
                    else:
                        step=4*t
                        row={"shape" if part=="A" else "pos":v}
                        area=part
                    history.append(dict(part=area,path=key,group=g,step=step,**{k:row.get(k) for k in
                               ("shape","pos","initial","old","recent","lost")}))
            if part=="B":
                for k,raw in data["extra"].items():
                    value=raw[a:b]
                    if (value==-1.).all():
                        assert k!="post" and g not in ("main","shift","blank")
                        continue
                    assert np.isfinite(value).all()
                    z=value.mean(0)
                    labels=data["names"][part][:z.shape[1]]
                    m=dict(zip(labels,z.mean(0)))
                    tp,fp,fn=[z[:,labels.index(label)] for label in ("etp","efp","efn")]
                    diagnostics.append(dict(group=g,source=k,**m,missing_f1=float(np.mean(2*tp/(2*tp+fp+fn)))))
    for part in "ABP":
        paths=sorted({r["path"] for r in latencies if r["part"]==part})
        for key in paths:
            subset=[r for r in latencies if r["part"]==part and r["path"]==key]
            times=[v["seconds"] for v in subset]
            control.append(dict(part=part,path=key,n=len(times),units=sum(v["n"] for v in subset),
                median=float(np.median(times)),p95=float(np.quantile(times,.95)),peak=max(v["peak"] for v in subset),
                gpu_ms=float(np.median([v["ms"] for v in subset])),throughput=sum(v["n"] for v in subset)/sum(times)))
    obj=dict(lock=SEAL,panel=sig,independent=panel["independent"],stages=total,
             trajectories=sum(v["trajectories"] for v in total.values()),substeps=sum(v["steps"] for v in total.values()),
             saved=sum(v["saved"] for v in total.values()),real_probes=11520,nominal_probes=46080,probe_length=96,
             violations=0,astra_calls=0,program=sha(__file__),comparisons=len(comparisons),decisions=len(scored))
    assert obj["decisions"]==8
    entries={str(k.relative_to(S)):h for k,h in files}
    assert len(entries)==len(files)==751
    inventory=dict(files=entries,bytes=sum(k.stat().st_size for k,h in files),panel=sig,program=sha(__file__))
    OUT.mkdir()
    for part,(streams,names,layout,rows,seeds) in gathered.items():
        save_cases(part,streams,names,layout)
        write("metrics_"+part,rows)
        write("seeds_"+part,seeds)
        write("series_"+part,[v for v in history if v["part"]==part])
    for key,rows in (("paired",comparisons),("gates",scored),("performance",control),
                     ("timing",latencies),("batches",detail),("sensors",diagnostics)):
        write(key,rows)
    for k,z in (("summary",obj),("inventory",inventory)):
        with (OUT/(k+".json")).open("x",encoding="utf8") as fp:
            json.dump(z,fp,indent=2,allow_nan=False,sort_keys=True)
            fp.write("\n")
    print("EXPORT",obj,inventory["bytes"],flush=True)


if __name__=="__main__":
    export()
