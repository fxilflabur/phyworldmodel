"""Frozen paired inference analysis. Reads only aggregate sufficient statistics from each trajectory."""
from pathlib import Path
import csv
import time
import json
import numpy as np
import core32 as C
from score32 import FIELDS,TIMES,SCHEMES,PAIRS
import gate32

R=C.RECORDS
OUT=R/"tables"
IDX={k:i for i,k in enumerate(FIELDS)}
NOM=256
CONTROL=64
K=10000
SAMPLE_SEED=2026122732
LOADS=("X","Y","biaxial","oblique")
SWITCH=("record","write")


def table(name,rows):
    path=OUT/(name+".csv")
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_job(arm,seed,kind):
    phase="score" if kind=="score" else "diag"
    return C.utc_job(phase,kind+arm,seed)


def primitive(a):
    """a ends with the additive statistics of a set of scenes."""
    def v(k):
        return a[...,IDX[k]]
    def div(n,d):
        return np.divide(n,d,out=np.full_like(n,np.nan,dtype=np.float64),where=d>0)
    def f1(p):
        return div(2*v(p+"tp"),2*v(p+"tp")+v(p+"fp")+v(p+"fn"))
    return dict(f1=f1(""),precision=div(v("tp"),v("tp")+v("fp")),
                recall=div(v("tp"),v("tp")+v("fn")),cross_f1=f1("cross_"),nll=div(v("nll_sum"),v("active")))


def number(x):
    return float(x) if np.isfinite(x) else ""


def summary(a):
    # shape seeds by valid families by fields
    measures=primitive(a.sum(1))
    row={k:number(a[...,i].mean()) for i,k in enumerate(FIELDS) if k not in
         ("nll_sum","tp","fp","fn","active","cross_tp","cross_fp","cross_fn")}
    row.update({k:number(v.mean()) for k,v in measures.items()})
    row["p95_pos"]=float(np.quantile(a[:,:,0],.95,axis=1).mean())
    return row


def bootstrap(w,valid):
    subset=w[:,valid]
    den=subset.sum(1,keepdims=True)
    return subset[den[:,0]>0]/den[den[:,0]>0]


def ci(x):
    if not np.isfinite(x[0]):
        return "","",""
    lo,hi=np.nanquantile(x[1:],[.025,.975])
    return float(x[0]),float(lo),float(hi)


def metric_boot(w,x):
    linear=w@x.mean(0)[:,[0,1,2,IDX["cc_error"]]]
    values={k:linear[:,j] for j,k in enumerate(("pos","vel","block","cc_error"))}
    sufficient=x[:,:,[IDX[k] for k in ("tp","fp","fn","nll_sum","active")]]
    a=(w@sufficient.transpose(1,0,2).reshape(len(x[0]),-1)).reshape(len(w),len(x),5)
    tp,fp,fn,ll,count=np.moveaxis(a,-1,0)
    div=2*tp+fp+fn
    values["f1"]=np.divide(2*tp,div,out=np.full_like(tp,np.nan),where=div>0).mean(1)
    values["nll"]=(ll/count).mean(1)
    return values


def load():
    raw={}
    reports=[]
    identities={}
    source={}
    panel=C.digest(R/"panel.json")
    for arm in C.STEMS:
        all_runs=[]
        for seed in C.SEEDS:
            d={}
            for kind in ("score","diag"):
                rec=read_job(arm,seed,kind)
                f=C.S/f"stats/{kind}{arm}_{seed}.npz"
                assert rec["stats_sha"]==C.digest(f) and rec["panel_sha"]==panel and rec["oracle"] is False
                with np.load(f,allow_pickle=False) as z:
                    for key,val in z.items():
                        assert np.isfinite(val).all()
                        if key.startswith(("target_","valid_")) or key=="mode":
                            assert np.array_equal(identities.setdefault(key,val),val),key
                        else:
                            assert key not in d
                            d[key]=val.astype(np.float64)
                for q in rec["groups"]:
                    for b,item in q["branches"].items():
                        assert item["finite"] and not any(item["violations"])
                        reports.append(dict(arm=arm,seed=seed,branch=b,offset=q["offset"],n=item["n"],
                              seconds=item["wall_s"],cuda_ms=item["gpu_ms"],score_s=item["score_s"],
                              peak_mib=item["peak_mib"],first_tokens=item["first_tokens"],last_tokens=item["last_tokens"],
                              force=item["residual"][0],torque=item["residual"][1],momentum=item["residual"][2],
                              peak_tokens=item["component_max"],refined=item["active_refinements"]))
            assert all(d[k].shape==(320,6,len(FIELDS)) for k in SCHEMES)
            for k in SCHEMES:
                if not SCHEMES[k][0]:
                    assert not d[k][:,:,IDX["physical_removed"]].any()
            all_runs.append(d)
        raw[arm]={name:np.stack([row[name] for row in all_runs]) for name in all_runs[0]}
    table("batches",reports)
    return raw,identities,reports


def main():
    start=time.monotonic()
    lock=gate32.check_seal()
    gate32.success("score",15)
    gate32.success("diag",15)
    OUT.mkdir()
    raw,ids,profile=load()
    rng=np.random.default_rng(SAMPLE_SEED)
    draws=rng.integers(0,NOM,(K,NOM))
    count_weights=np.zeros((K+1,NOM),dtype=np.float64)
    count_weights[0]=1
    np.add.at(count_weights,(1+np.arange(K)[:,None],draws),1.)
    main_rows=[]
    seeds=[]
    family=[]
    event_rows=[]
    modes=[]
    worst=[]
    pair_rows=[]
    timeline=[]
    gates={}
    panel_docs=[]
    for at in (C.EARLY,C.LATE):
        events=ids[f"target_{at}"]
        ok=ids[f"valid_{at}"]
        for name,selection in [("test",slice(0,256)),("low",slice(256,320))]:
            hit=events[selection]
            valid=hit<=256
            panel_docs.append(dict(group=name,origin=at//4,scenes=len(hit),real_events=int(valid.sum()),
                  no_event=int((~valid).sum()),median_first_frame=number(np.median(hit[valid]/4) if valid.any() else np.nan),
                  **{k:int(v) for k,v in zip(TIMES,ok[selection].sum(0))}))
    for a in C.STEMS:
        data=raw[a]
        for branch in SCHEMES:
            at=C.LATE if branch.startswith("late") else C.EARLY
            observed=ids[f"target_{at}"]
            valid=ids[f"valid_{at}"]
            pred=data[branch+"_hit"]
            for group,sel in (("test",np.arange(256)),("low",np.arange(256,320))):
                ground=observed[sel][None,:]
                forecasts=pred[:,sel]
                both=(ground<=256)&(forecasts<=256)
                missed=(ground<=256)&(forecasts>256)
                false=(ground>256)&(forecasts<=256)
                delta=(forecasts-ground)/4.
                total_both=int(both.sum())
                event_rows.append(dict(arm=a,branch=branch,origin=at//4,group=group,scenes=len(sel),
                    true_hits=int((ground<=256).sum()),no_event=int((ground>256).sum()),
                    matched_mean=total_both/5,missed_mean=float(missed.sum()/5),false_alarm_mean=float(false.sum()/5),
                    signed_frames=number(delta[both].mean() if total_both else np.nan),
                    mae_frames=number(np.abs(delta[both]).mean() if total_both else np.nan),
                    censored_mae_frames=float((np.abs(delta)*(ground<=256)).sum()/max(1,(ground<=256).sum()*5))))
                for ti,time_name in enumerate(TIMES):
                    mask=valid[sel,ti]
                    if not mask.any():
                        continue
                    ix=sel[mask]
                    arr=data[branch][:,ix,ti,:]
                    row=dict(arm=a,branch=branch,origin=at//4,group=group,h=time_name,n=len(ix))
                    main_rows.append(dict(**row,**summary(arr)))
                    if group!="test":
                        continue
                    for i,seed in enumerate(C.SEEDS):
                        seeds.append(dict(**row,seed=seed,**summary(arr[i:i+1])))
                    if branch in SWITCH:
                        for lid,load_mode in enumerate(LOADS):
                            indices=ids["mode"][ix]==lid
                            if indices.any():
                                modes.append(dict(arm=a,branch=branch,loading=load_mode,h=time_name,
                                                  n=int(indices.sum()),**summary(arr[:,indices])))
                        by_scene=arr[:,:,0].mean(0)
                        top=int(by_scene.argmax())
                        worst.append(dict(arm=a,branch=branch,h=time_name,family=int(ix[top]),
                                          loading=LOADS[int(ids["mode"][ix[top]])],pos=float(by_scene[top])))
        for ti,time_name in enumerate(TIMES):
            ok=ids["valid_76"][:NOM,ti]
            for fam in np.flatnonzero(ok):
                z=data["write"][:,fam,ti,0]
                h=data["record"][:,fam,ti,0]
                family.append(dict(arm=a,h=time_name,family=int(fam),record=float(h.mean()),write=float(z.mean()),
                              delta=float((z-h).mean())))
            for late in (False,True):
                valid=ids["valid_128" if late else "valid_76"][:NOM,ti]
                if not valid.any():
                    continue
                w=bootstrap(count_weights,valid)
                compares=[(l,r) for l,r in PAIRS if l.startswith("late")==late]
                branches=set(x for pair in compares for x in pair)
                def take(b):
                    return data[b][:,:NOM,ti,:][:,valid,:]
                dist={b:metric_boot(w,take(b)) for b in branches}
                for left,right in compares:
                    al,ar=take(left),take(right)
                    for col in ["pos","vel","block","f1","nll","cc_error"]:
                        c=dist[left][col]-dist[right][col]
                        diff,lo,hi=ci(c)
                        if diff=="":
                            continue
                        den=dist[right][col][0]
                        item=dict(arm=a,left=left,right=right,h=time_name,metric=col,n=int(valid.sum()),
                                  draws=len(c)-1,delta=diff,lo=lo,hi=hi,
                                  relative=number(diff/den if abs(den)>1e-16 else np.nan),
                                  seed_wins="",family_wins="")
                        if col=="pos":
                            de=al[...,0]-ar[...,0]
                            item["seed_wins"]=int((de.mean(1)<0).sum())
                            item["family_wins"]=int((de.mean(0)<0).sum())
                        pair_rows.append(item)
        for j in range(45):
            w=count_weights/NOM
            data1=data["write_timeline"][:,:NOM,j]
            data0=data["record_timeline"][:,:NOM,j]
            z=(data1-data0)[:,:,0].mean(0)
            diff,lo,hi=ci(w@z)
            timeline.append(dict(arm=a,frame=j+20,record_pos=float(data0[:,:,0].mean()),
                write_pos=float(data1[:,:,0].mean()),delta=diff,lo=lo,hi=hi,
                record_vel=float(data0[:,:,1].mean()),write_vel=float(data1[:,:,1].mean()),
                true_new=float(data1[:,:,2].mean()),record_pred=float(data0[:,:,3].mean()),
                write_pred=float(data1[:,:,3].mean())))
        def gate_row(t):
            return next(r for r in pair_rows if r["arm"]==a and r["h"]==t and r["metric"]=="pos" and
                        r["left"]=="write" and r["right"]=="record")
        gates[a]=dict(pre=bool(gate_row("before")["relative"]<=.02),
                      after8=bool(gate_row("after8")["hi"]<0),after16=bool(gate_row("after16")["hi"]<0))
        gates[a]["pass"]=all(gates[a].values())
    cross=[]
    for l,r in [("R","D"),("T","D"),("T","R")]:
        for b in ("record","write","common"):
            for i,h in enumerate(TIMES):
                selection=ids["valid_76"][:NOM,i]
                if not selection.any():
                    continue
                diff=raw[l][b][:,:NOM,i,0][:,selection]-raw[r][b][:,:NOM,i,0][:,selection]
                d,lo,hi=ci(bootstrap(count_weights,selection)@diff.mean(0))
                cross.append(dict(left=l,right=r,branch=b,h=h,n=int(selection.sum()),delta=d,
                                  lo=lo,hi=hi,seed_wins=int((diff.mean(1)<0).sum())))
    for key,rows in [("metrics",main_rows),("seeds",seeds),("paired",pair_rows),("event_time",event_rows),
                     ("strata",modes),("worst",worst),("denominators",panel_docs),
                     ("paired_families",family),("timeline",timeline),("cross_models",cross)]:
        table(key,rows)
    limits=C.utc_job("audit","audit",42)["reference"]["limits"]
    maxima=[max(r[v] for r in profile) for v in ("force","torque","momentum")]
    assert all(x<=y for x,y in zip(maxima,limits))
    passed=[a for a in C.STEMS if gates[a]["pass"]]
    out=dict(run=C.W.name,stage="P3.2",completed=True,verdict="ALL_PASS" if len(passed)==3 else
             ("PARTIAL" if passed else "STOP"),passed_arms=passed,gates=gates,arms=C.STEMS,seeds=C.SEEDS,
             families=NOM,low_controls=CONTROL,bootstrap=K,seed=SAMPLE_SEED,limits=limits,max_residuals=maxima,
             primary="write minus record, identical weights, FP32 deterministic, batch 64",
             variant_count=len(SCHEMES),trajectories=sum(x["n"] for x in profile),violations=0,
             frozen=C.digest(R/"freeze.json"),panel=C.digest(R/"panel.json"),elapsed_s=time.monotonic()-start,astra_calls=0)
    C.save_json(OUT/"summary.json",out)
    print(json.dumps(out,indent=2))
    for z in pair_rows:
        if z["metric"]=="pos" and z["left"]=="write" and z["right"]=="record":
            print(z)


if __name__=="__main__":
    main()
