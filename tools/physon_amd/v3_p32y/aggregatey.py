"""Confirmation tables, fixed acceptance rules, and separately labelled twin diagnostics."""
from pathlib import Path
import csv
import json
import numpy as np
from statistics import mean,median
import panel
from gate32 import R,W,S,digest,read,success
from effects import value,weights
from measurex import HORIZONS,COLUMNS
from confirmation import FIELDS
from aggregatex import combine,seed_mean

OUT=R/"tables"
SEEDS=range(42,47)
CANDIDATES=("record","write","policy","hybrid")
MATERIAL=("constant",*[f"{g}_{p}" for g in ("hidden","visible") for p in ("midpoint","draw1","mean4","mean16","member")])
INDEX={k:i for i,k in enumerate(COLUMNS)}
COMPARISONS=(("write","record"),("policy","write"),("policy","record"),("hybrid","write"),
             ("hybrid","policy"),("hybrid","record"),("visible_midpoint","constant"),("hidden_midpoint","constant"),
             ("visible_mean16","visible_mean4"),("visible_mean16","visible_draw1"),("visible_mean16","write"),
             ("visible_member","write"),("visible_midpoint","write"),("visible_mean16","visible_midpoint"),
             ("visible_mean16","hybrid"),("visible_member","visible_mean16"),
             *((f"visible_{q}",f"hidden_{q}") for q in ("midpoint","draw1","mean4","mean16","member")))


def save(name,rows):
    with (OUT/f"{name}.csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def twins(w):
    data=[]
    for j in range(4):
        phase="twin-base" if j==0 else "twin-rest"
        out=read(R/f"{phase}/twins_{j}.json")["result"]
        assert out["exact"] and out["prefix_checks"]==256
        data.extend(out["rows"])
    summaries=[]
    for at in (19,32):
        for visibility in (0,1):
            rows=[v for v in data if v["origin"]==at and v["visible"]==visibility]
            assert [v["family"] for v in rows]==list(range(256))
            assert not visibility or all(r["damage_diff"]==0. for r in rows)
            stats=dict(origin=at,visible=visibility,n=256,distinct=sum(r["xor"]>0 for r in rows),
                       iou=sum(r["both"] for r in rows)/sum(r["union"] for r in rows))
            for f in ("xor","time_diff","damage_diff","edits"):
                stats[f]=mean(r[f] for r in rows)
            for f in ("x_end","x_window","x_16","v_end","v_window","v_16"):
                result=value(w,np.array([v[f] for v in rows])*.5,np.ones(256,bool))
                for k in ("mean","lo","hi"):
                    stats[f+"_bound_"+k]=result[k]
            summaries.append(stats)
    save("twins",summaries)


def release(name):
    v=read(R/"confirm-run"/(name+".json"))["result"]
    path=S/"stats"/(name+".npz")
    assert digest(path)==v["stats_sha"]
    assert v["panel"]==digest(R/"confirm.json")
    with np.load(path,allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    return a,v


def timing(name,rec):
    if "groups" in rec:
        sets=[(g["offset"],g["branches"]) for g in rec["groups"]]
    else:
        assert rec["prediction_end"]<rec["labels_opened"]
        sets=[(64*rec["batch"],rec["branches"])]
    out=[]
    for offset,items in sets:
        for p in items:
            assert p["violations"]==0 and max(p["residual"])<=32*np.finfo(np.float32).eps
            out.append(dict(job=name,offset=offset,branch=p["name"],n=p["n"],steps=p["steps"],seconds=p["seconds"],
                            score_s=p["score_s"],cuda_ms=p["cuda_ms"],peak_mib=p["peak_mib"],force=p["residual"][0],
                            torque=p["residual"][1],momentum=p["residual"][2]))
    assert sum(s["n"] for s in out)==rec["work_units"]
    assert sum(s["steps"]*s["n"] for s in out)==rec["scored_steps"]
    return out


def material_metrics(origin,visible,q,low=False):
    m=q[256:] if low else q[:256]
    r=dict(zip(FIELDS,m.sum(0)))
    live=r["n"]
    n=r["known"]
    unknown=live-n
    def rate(a,b):
        return float(a/b) if b else None
    return dict(origin=origin,condition=visible,group="low" if low else "test",scenes=len(m),live=int(live),
                measured=int(n),future=int(r["changed"]),measured_frac=n/live,
                future_covered=rate(r["future_known"],r["changed"]),
                mae=r["total_error"]/live,coverage=r["inside"]/live,width=r["total_width"]/live,
                observed_mae=rate(r["measured_err"],n),observed_hit=rate(r["measured_inside"],n),
                observed_width=rate(r["measured_width"],n),unknown_mae=rate(r["missed_error"],unknown),
                unknown_hit=rate(r["missed_inside"],unknown),unknown_width=rate(r["missed_width"],unknown),
                brier=r["brier"]/live,saturated=int(r["count_saturated"]),
                center=r["mean_q"]/len(m),center_sd=r["sd_q"]/len(m))


def gate(metrics,paired,arm,origin,branch):
    def pick(h,p,group="test"):
        return next(q for q in metrics if q["arm"]==arm and q["origin"]==origin and q["group"]==group and q["h"]==h and q["path"]==p)
    def pair(h,k="pos"):
        return next(q for q in paired if q["arm"]==arm and q["origin"]==origin and q["left"]==branch and
                    q["right"]=="write" and q["h"]==h and q["metric"]==k)
    a=pair("end")
    fdelta=pick("end",branch)["f1"]-pick("end","write")["f1"]
    a16=pair("after16")["relative"]
    a8=pair("after8")["relative"]
    vel=pair("end","vel")["relative"]
    fp=pick("end",branch,"low")["fp"]
    motion=bool(a["hi"]<0 and a16<=.02 and vel<=.05 and fp==0 and (a8<=.05 or branch=="hybrid"))
    joint=bool(motion and fdelta>=(-.02 if branch=="policy" else 0.))
    return dict(arm=arm,origin=origin,path=branch,relative_end=a["relative"],delta_end_hi=a["hi"],cost16=a16,
                cost8=a8,cost_vel=vel,low_fp=fp,f1_delta=fdelta,motion=motion,joint=joint)


def main():
    lock=panel.check()
    assert read(R/"confirm.json")["at"]<success("confirm-run",20)["registered"]
    w=weights(rng=lock["rng"])
    timings=[]
    material=[]
    for i in range(5):
        name=f"belief_{i}"
        d,meta=release(name)
        material.append(d)
        timings+=timing(name,meta)
    field={k:np.concatenate([z[k] for z in material]) for k in material[0]}
    modes=field["mode"]
    assert modes.shape==(320,) and np.bincount(modes[:256]).tolist()==[64]*4
    rows=[]
    paired=[]
    sets=[]
    details=[]
    gates=[]
    indicators=[]
    denom=[]
    for arm in "RDT":
        collection=[]
        for seed in SEEDS:
            key=f"compare{arm}_{seed}"
            a,rec=release(key)
            timings+=timing(key,rec)
            assert np.array_equal(a["mode"],modes)
            collection.append(a)
        for origin in ((19,32) if arm=="D" else (19,)):
            root=f"o{origin}_"
            valid=field[root+"valid"]
            assert all(np.array_equal(z[root+"valid"],valid) for z in collection)
            matrix={path:np.stack([z[root+path] for z in collection]) for path in CANDIDATES if arm=="D" or path!="hybrid"}
            if arm=="D":
                for path in MATERIAL:
                    matrix[path]=field[root+path][None]
                for visible in ("hidden","visible"):
                    for low in (False,True):
                        indicators.append(material_metrics(origin,visible,field[root+visible+"_estimates"],low))
                for group,sl in (("test",slice(0,256)),("low",slice(256,None))):
                    denom.append(dict(group=group,origin=origin,**{k:int(valid[sl,j].sum()) for j,k in enumerate(HORIZONS)}))
            for name,x in matrix.items():
                assert x.shape[1:]==(320,4,len(COLUMNS)) and np.isfinite(x).all()
                assert (x[:,:,3,INDEX["true"]][:,256:]==0.).all()
            for j,h in enumerate(HORIZONS):
                ok=valid[:256,j]
                for name,x in matrix.items():
                    label=arm if name in CANDIDATES else "physics"
                    for group,sl in (("test",slice(0,256)),("low",slice(256,None))):
                        mask=valid[sl,j]
                        if not mask.any():
                            continue
                        by_seed=[combine(k[sl,j][mask]) for k in x]
                        tag=dict(arm=label,origin=origin,path=name,group=group,h=h,n=int(mask.sum()))
                        row=seed_mean(by_seed)
                        pe=x[:,sl,j,0][:,mask].mean(0)
                        row.update(p95=np.quantile(pe,.95),worst=pe.max())
                        rows.append(dict(**tag,**row))
                        if name in CANDIDATES:
                            for seed,res in zip(SEEDS,by_seed):
                                details.append(dict(**tag,seed=seed,**res))
                pos={name:x[:,:256,j,0].mean(0) for name,x in matrix.items()}
                for i in range(256):
                    sets.append(dict(arm=arm,origin=origin,h=h,family=i,valid=int(ok[i]),mode=int(modes[i]),
                                     **{k:pos[k][i] if k in pos else "" for k in (*CANDIDATES,*MATERIAL)}))
                for name,ref in COMPARISONS:
                    if name not in matrix or ref not in matrix:
                        continue
                    for key in ("pos","vel","nll","whole_pos","whole_vel"):
                        if key.startswith("whole") and h!="end":
                            continue
                        def observations(path):
                            z=matrix[path][:,:256,j]
                            v=z[:,:,INDEX[key]]
                            return v/z[:,:,INDEX["active"]] if key=="nll" else v
                        a,b=observations(name),observations(ref)
                        if key=="nll" and ((a<0).any() or (b<0).any()):
                            continue
                        z=a.mean(0)-b.mean(0)
                        base=float(b[:,ok].mean())
                        res=value(w,z,ok)
                        paired.append(dict(arm=arm,origin=origin,h=h,left=name,right=ref,metric=key,
                                           base=base,relative=res["mean"]/base if base else None,**res))
            gates.append(gate(rows,paired,arm,origin,"policy"))
            if arm=="D":
                gates.append(gate(rows,paired,arm,origin,"hybrid"))
    OUT.mkdir()
    twins(w)
    for name,values in (("metrics",rows),("paired",paired),("seeds",details),("family_pos",sets),
                        ("timing",timings),("material",indicators),("denominators",denom),("gates",gates)):
        save(name,values)
    total=sum(item["n"] for item in timings)
    ticks=sum(item["n"]*item["steps"] for item in timings)
    summary=dict(stage="P3.2Y",origin=19,additional_origin=32,protocol=digest(R/"frozen.json"),
                 panel=digest(R/"confirm.json"),n=256,low=64,seeds=list(SEEDS),resampling=lock["rng"],
                 bootstrap=10000,trajectories=total,substeps=ticks,violations=0,physical_checks="pass",
                 max_residual={k:max(z[k] for z in timings) for k in ("force","torque","momentum")},
                 gates=gates,disambiguation="policy at 32 is descriptive only",astra_calls=0)
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print("OK",summary,flush=True)


if __name__=="__main__":
    main()
