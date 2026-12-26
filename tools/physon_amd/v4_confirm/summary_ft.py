"""Scoring on immutable independent cases. No optimization or threshold selection."""
import csv
import json
from statistics import median,mean
import numpy as np
from gate32 import R,S,W,digest,read,success
from holdout4 import check
from matrix4 import (SEEDS,SUBSET,OLD,NEW,partition,variants,MAIN,COMMON,COMPLETE,AUX,moment,
                     COMPARISONS,EXPLAIN,SENSORY,DROP,GROUPS)
from measurex import COLUMNS,HORIZONS
from aggregatex import combine,seed_mean
from cross4 import resample,gates,DIMS

OUT=R/"tables"
MODES=("X","Y","biaxial","oblique")
N=704
EXTRA=("speed_mae","cosine","specific_kinetic_delta","specific_kinetic_abs")


def write(name,rows):
    with (OUT/(name+".csv")).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_all():
    raw={}
    extra={}
    for name in COMPLETE+AUX:
        shape=(512,len(SUBSET)) if name in AUX else (704,len(SEEDS))
        raw[name]=np.full((*shape,4,len(COLUMNS)),np.nan)
        extra[name]=np.full((*shape,4),np.nan)
    masks={k:np.zeros((N,4),bool) for k in ("19","32")}
    mode=np.full(N,-1)
    hit=np.zeros((N,16),bool)
    runs=[]
    steps=0
    work_units=0
    for job in range(80):
        seed,ids=partition(job)
        j=seed-101
        q=read(R/f"score/paired_{job}.json")["result"]
        path=S/f"stats/paired_{job}.npz"
        assert q["stats_sha"]==digest(path) and q["panel"]==digest(R/"panel.json")
        assert q["seed"]==seed and q["offsets"]==list(ids)
        with np.load(path,allow_pickle=False) as z:
            stats={k:z[k] for k in z.files}
        assert q["methods"]==list(variants(seed,ids[0]))
        assert len(q["groups"])==len(ids) and q["n"]==64*len(ids)
        steps+=q["scored_steps"]
        work_units+=q["work_units"]
        for i,batch in enumerate(ids):
            g=q["groups"][i]
            assert g["batch"]==batch
            sl=slice(64*batch,64*batch+64)
            part=slice(64*i,64*i+64)
            assert not hit[sl,j].any()
            hit[sl,j]=True
            if mode[sl.start]<0:
                mode[sl]=stats["mode"][part]
                for k in masks:
                    masks[k][sl]=stats["valid"+k][part]
            assert np.array_equal(mode[sl],stats["mode"][part])
            for k in masks:
                assert np.array_equal(masks[k][sl],stats["valid"+k][part])
            for name in variants(seed,batch):
                key=q["reused"].get(name,name)
                z=g["paths"][key]
                assert z["n"]==64 and z["steps"]==256-moment(name)
                assert not z["violations"] and z["finite"]
                assert max(z["residual"])<=32*np.finfo(np.float32).eps
                if key!=name:
                    assert name in COMMON and np.array_equal(stats[name],stats[key])
                runs.append(dict(job=job,seed=seed,batch=batch,path=name,executed=key,n=z["n"],steps=z["steps"],
                                 seconds=z["seconds"],cuda_ms=z["gpu_ms"],score_s=z["score_s"],peak=z["peak"],
                                 capture=z["captured"],force=z["residual"][0],torque=z["residual"][1],
                                 momentum=z["residual"][2],limit=z["limit"],prob_scale=z["read_scale"]))
                raw[name][sl,j]=stats[name][part]
                extra[name][sl,j]=stats[name+"_detail"][part]
    assert hit.all() and (mode>=0).all()
    for name in raw:
        v=raw[name]
        assert np.isfinite(v).all() and np.isfinite(extra[name]).all()
        idx=COLUMNS.index
        assert np.array_equal(v[:,:,:,idx("tp")]+v[:,:,:,idx("fn")],v[:,:,:,idx("true")])
        assert np.array_equal(v[:,:,:,idx("tp")]+v[:,:,:,idx("fp")],v[:,:,:,idx("given")])
    real=[q for q in runs if q["path"]==q["executed"]]
    assert sum(q["n"] for q in real)==work_units
    assert sum(q["n"]*q["steps"] for q in real)==steps
    for low,high in GROUPS.values():
        assert np.bincount(mode[low:high]).tolist()==[(high-low)//4]*4
    return raw,extra,masks,mode,runs,steps,work_units


def performance(runs):
    output=[]
    for name in COMPLETE+AUX:
        # Use only in-distribution cases for the deployment comparison.
        g=[q for q in runs if q["path"]==name and q["batch"]<8]
        assert len(g)==(64 if name in AUX else 128)
        dt=[q["seconds"] for q in g]
        output.append(dict(name=name,n=len(g)*64,batches=len(g),median=median(dt),p95=np.quantile(dt,.95),
                           rate=64*len(dt)/sum(dt),peak=max(q["peak"] for q in g),
                           reused=sum(q["path"]!=q["executed"] for q in g)))
    return output


def statistics(raw,extra,valid,mode):
    rows=[]
    seeds=[]
    strata=[]
    for name,v in raw.items():
        origin=name[-2:]
        for group,(a,b) in GROUPS.items():
            if name in AUX and group!="nominal":
                continue
            s=v.shape[1]
            for j,h in enumerate(HORIZONS):
                ok=valid[origin][a:b,j]
                if not ok.any():
                    continue
                p=v[a:b,:,j][ok]
                tag=dict(group=group,name=name,h=h,n=int(ok.sum()),seeds=s,origin=int(origin))
                vals=[combine(p[:,idx]) for idx in range(s)]
                avg=seed_mean(vals)
                points=p[:,:,0].mean(1)
                features={k:extra[name][a:b,:,i].mean() if h=="end" else None for i,k in enumerate(EXTRA)}
                rows.append(dict(**tag,**avg,**features,p95=np.quantile(points,.95),worst=points.max()))
                for seed,z in zip(SEEDS,vals):
                    seeds.append(dict(**tag,seed=seed,**z))
                if group=="nominal" and h in ("after16","end"):
                    local_modes=mode[a:b][ok]
                    for code,title in enumerate(MODES):
                        sel=p[local_modes==code]
                        strata.append(dict(name=name,h=h,origin=origin,load=title,n=len(sel),seeds=s,
                                           **seed_mean([combine(sel[:,k]) for k in range(s)])))
    return rows,seeds,strata


def errors(raw):
    values={}
    for name,z in raw.items():
        m=[z[:,:,1,0],z[:,:,2,0],z[:,:,3,0],z[:,:,3,1],z[:,:,3,COLUMNS.index("whole_pos")],
           z[:,:,3,COLUMNS.index("whole_vel")]]
        values[name]=np.stack(m,-1)
    return values


def portable(raw,valid,mode):
    # Only aggregate errors, no trajectories, masks by bond, material fields or teacher labels.
    for key,x in raw.items():
        n,s,_=x.shape
        with (OUT/f"error_{key}.csv").open("x",encoding="utf8",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["family","mode","seed","valid8","valid16",*DIMS])
            flags=valid[key[-2:]]
            for i in range(n):
                for j in range(s):
                    w.writerow([i,mode[i],101+j,int(flags[i,1]),int(flags[i,2]),*[format(v,".12g") for v in x[i,j]]])


def contrast(raw,valid):
    results=[]
    for tag,(a,b) in (("nominal",(0,512)),("stress",(576,704))):
        x={k:v[a:b] for k,v in raw.items() if k in COMPLETE}
        mask={k:v[a:b] for k,v in valid.items()}
        p=resample(x,mask,COMPARISONS,draws=50000 if tag=="nominal" else 10000)
        results.extend(dict(group=tag,**q) for q in p)
    # Retraining and controlled perturbations have eight matched seeds.
    x={k:v[:512,:8] for k,v in raw.items()}
    mask={k:v[:512] for k,v in valid.items()}
    results.extend(dict(group="nominal",**q) for q in resample(x,mask,EXPLAIN,draws=10000))
    return results

def load_effects(raw,masks,modes):
    # Exploratory load-stratified contrasts. The primary correction is applied only in the full panel.
    rows=[]
    for i,g in enumerate(MODES):
        sel=np.where(modes[:512]==i)[0]
        chunks={key:values[sel] for key,values in raw.items() if key in COMPLETE}
        good={key:v[sel] for key,v in masks.items()}
        work=resample(chunks,good,MAIN,draws=10000,rng=2026124041+i)
        rows.extend(dict(load=g,**r) for r in work)
    return rows


def main():
    lock=check()
    assert read(R/"panel.json")["at"]<success("score",80)["registered"]
    raw,aux,valid,mode,logs,steps,count=load_all()
    measurements,perseed,strata=statistics(raw,aux,valid,mode)
    scalars=errors(raw)
    perf=performance(logs)
    paired=contrast(scalars,valid)
    load=load_effects(scalars,valid,mode)
    judgement=gates(paired,measurements,perf,MAIN)
    groups=[]
    for key,(a,b) in GROUPS.items():
        for origin in ("19","32"):
            group=dict(group=key,origin=origin,n=b-a,**{h:int(valid[origin][a:b,j].sum()) for j,h in enumerate(HORIZONS)})
            groups.append(group)
    summary=dict(stage="FT3",n=512,low=64,stress=128,trajectories=count,substeps=steps,scenes=704,
                 paired_cells=len(logs)*64,declared=lock["paths"],controls=lock["controls"],
                 primary=judgement,violation_count=0,program=digest(W/"src/summary_ft.py"),
                 residuals={k:max(r[k] for r in logs) for k in ("force","torque","momentum")},
                 panel=digest(R/"panel.json"),lock=digest(R/"lock.json"),astra_calls=0)
    OUT.mkdir()
    for kind,rows in (("metrics",measurements),("seeds",perseed),("performance",perf),("paired",paired),
                      ("strata",strata),("loads",load),("timing",logs),("decision",judgement),("groups",groups)):
        write(kind,rows)
    portable(scalars,valid,mode)
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print(summary,flush=True)


if __name__=="__main__":
    main()
