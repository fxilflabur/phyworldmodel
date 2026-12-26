"""Summarize ordinary predictions separately from privileged interventions. CPU only."""
import csv
import json
import numpy as np
from gate32 import W,R,S,digest,read,success
from lockx import check
from effects import weights,decompose,value,FACTORS
from measurex import COLUMNS,HORIZONS

OUT=R/"tables"
SEEDS=list(range(42,47))
FIELDS=("record","write","probability","decision","dual","damage","known_k","known_c",
        "known_both","known_full","median",*[f"switch{i}" for i in range(8)])
ACCESS={k:("forecast" if k in FIELDS[:6] else "replay" if k=="switch0" else "oracle") for k in FIELDS}
PAIRS=(("write","record"),("decision","write"),("damage","write"),("probability","write"),
       ("dual","decision"),("dual","write"),("known_k","write"),("known_c","write"),
       ("known_both","write"),("known_full","known_both"),("median","write"),
       ("switch3","median"),("switch7","record"),("switch7","known_c"),
       *((f"switch{i}","write") for i in range(1,8)))
INDEX={k:i for i,k in enumerate(COLUMNS)}
MODES=("X","Y","biaxial","oblique")


def save(name,rows):
    with (OUT/f"{name}.csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load(arm,seed):
    f=R/f"interventions/investigate{arm}_{seed}.json"
    report=read(f)["result"]
    path=S/f"stats/diagnose{arm}_{seed}.npz"
    assert report["stats_sha"]==digest(path)
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files},report


def safe(a,b):
    return float(a/b) if b else None


def combine(x):
    result={k:float(x[:,i].mean()) for i,k in enumerate(COLUMNS)}
    def total(k):
        return x[:,INDEX[k]].sum()
    tp,fp,fn=map(total,("tp","fp","fn"))
    result.update(f1=safe(2*tp,2*tp+fp+fn),prec=safe(tp,tp+fp),recall=safe(tp,tp+fn),
                  cross_f1=safe(2*total("cross_tp"),2*total("cross_tp")+total("cross_fp")+total("cross_fn")),
                  abs_time=safe(total("abs_time"),tp),signed_time=safe(total("signed_time"),tp),
                  nll=None if result["nll"]<0 else safe(total("nll"),total("active")))
    return result


def seed_mean(rows):
    out={}
    for k in rows[0]:
        v=[x[k] for x in rows if x[k] is not None]
        out[k]=float(np.mean(v)) if v else None
    return out


def calibration():
    curves=[]
    items=[]
    grid=[]
    for arm in "RDT":
        for seed in SEEDS:
            q=read(R/f"decisions/calibrate{arm}_{seed}.json")["result"]
            items.append(dict(arm=arm,seed=seed,old=q["original"]["threshold"],new=q["policy"]["threshold"],
                              read_old=q["original_score_scale"],read_new=q["score_scale"]))
            for branch in ("no_release","record","write","decision"):
                rec=q[branch]
                for scale,v in zip(rec["scales"],rec["nll"]):
                    curves.append(dict(arm=arm,seed=seed,branch=branch,scale=scale,nll=v,best=scale==rec["chosen"]))
            for entry in q["grid"]:
                grid.append(dict(arm=arm,seed=seed,cut=entry["cut"],feasible=entry["feasible"],cost=entry["cost"],
                                 before=entry["ratios"][0],after8=entry["ratios"][3],after16=entry["ratios"][4],
                                 end=entry["ratios"][5],selected=q["policy"]["threshold"]==entry["cut"]))
    save("calibration",curves)
    save("settings",items)
    save("thresholds",grid)


def main():
    q=check()
    jobs=success("interventions",15)
    assert jobs["registered"]>q["at"]
    common,_=load("D",42)
    val=common["valid"]
    modes=common["mode"]
    assert val.shape==(256,4) and val[:,-1].all()
    assert np.bincount(modes).tolist()==[64]*4
    w=weights()
    table=[]
    details=[]
    paired=[]
    factors=[]
    families=[]
    strata=[]
    times=[]
    coverage=[]
    for arm in "RDT":
        outputs=[]
        for seed in SEEDS:
            z,report=load(arm,seed)
            assert report["panel"]==q["panel"]
            assert np.array_equal(z["mode"],modes) and np.array_equal(z["valid"],val)
            for name in ("known_both","known_full"):
                z[name]=common[name]
            for name in FIELDS:
                a=z[name]
                assert a.shape==(256,4,len(COLUMNS)) and np.isfinite(a).all()
                assert np.array_equal(a[:,:,INDEX["tp"]]+a[:,:,INDEX["fn"]],a[:,:,INDEX["true"]])
                assert np.array_equal(a[:,:,INDEX["tp"]]+a[:,:,INDEX["fp"]],a[:,:,INDEX["given"]])
            for left,right in (("write","switch0"),("probability","write"),("dual","decision")):
                for j in range(len(COLUMNS)):
                    if j!=INDEX["nll"]:
                        assert np.array_equal(z[left][:,:,j],z[right][:,:,j]),(arm,seed,left,j)
            for j in ("fp","fn","abs_time"):
                assert not z["switch7"][:,:,INDEX[j]].any()
            for g in report["groups"]:
                assert g["replay_exact"]
                for name,perf in g["branches"].items():
                    assert perf["violations"]==0 and max(perf["residual"])<=32*np.finfo(np.float32).eps
                    times.append(dict(arm=arm,seed=seed,batch=g["batch"],path=name,n=perf["n"],
                                      wall_s=perf["seconds"],cuda_ms=perf["cuda_ms"],aggregate_s=perf["score_s"],
                                      peak_mib=perf["peak_mib"],force=perf["residual"][0],
                                      torque=perf["residual"][1],momentum=perf["residual"][2]))
            outputs.append(z)
        mats={k:np.stack([z[k] for z in outputs]) for k in FIELDS}
        for j,h in enumerate(HORIZONS):
            valid=val[:,j]
            n=int(valid.sum())
            assert n>0
            for name in FIELDS:
                x=mats[name][:,:,j]
                by_seed=[combine(a[valid]) for a in x]
                tag=dict(arm=arm,path=name,access=ACCESS[name],h=h,n=n)
                table.append(dict(**tag,**seed_mean(by_seed)))
                for seed,points in zip(SEEDS,by_seed):
                    details.append(dict(**tag,seed=seed,**points))
            avg_pos={name:mats[name][:,:,j,0].mean(0) for name in FIELDS}
            for i in range(256):
                families.append(dict(arm=arm,h=h,family=i,valid=int(valid[i]),mode=MODES[int(modes[i])],
                                     **{k:v[i] for k,v in avg_pos.items() if k not in ("probability","dual","switch0")}))
            for name,ref in PAIRS:
                keys=["pos","vel","nll"]
                if h=="end":
                    keys+=["tail_pos","whole_pos","whole_vel"]
                for metric in keys:
                    if name in ("probability","dual") and metric!="nll":
                        continue
                    def array(key):
                        x=mats[key][:,:,j]
                        y=x[:,:,INDEX[metric]]
                        return y/x[:,:,INDEX["active"]] if metric=="nll" else y
                    a,b=array(name),array(ref)
                    if metric=="nll" and ((a<0).any() or (b<0).any()):
                        continue
                    contrast=a-b
                    v=value(w,contrast.mean(0),valid)
                    base=float(b[:,valid].mean())
                    paired.append(dict(arm=arm,h=h,left=name,right=ref,metric=metric,ref=base,
                                       relative=safe(v["mean"],base),seed_wins=int((contrast[:,valid].mean(1)<0).sum()),
                                       **v))
            errors=np.stack([avg_pos[f"switch{i}"] for i in range(8)])
            parts,others=decompose(errors)
            gap=(errors[0]-errors[7])[valid].mean()
            for f,label in enumerate(FACTORS):
                stats=value(w,parts[f],valid)
                order=others[:,f,:][:,valid].mean(1)
                factors.append(dict(arm=arm,h=h,factor=label,share=safe(stats["mean"],gap),gap=gap,
                                    order_lo=order.min(),order_hi=order.max(),**stats))
            for mode,title in enumerate(MODES):
                ok=(modes==mode)&valid
                strata.append(dict(arm=arm,mode=title,h=h,n=int(ok.sum()),
                                   **{name:x[ok].mean() for name,x in avg_pos.items()},
                                   **{k:u[ok].mean() for k,u in zip(FACTORS,parts)}))
    for k in (76,128):
        totals=common["hint"+str(k)].sum(0)
        live,ever,now,truth_n,future,before,err,within=totals
        coverage.append(dict(origin=k//4,live=int(live),observed=int(ever),current=int(now),truth=int(truth_n),
                             observed_fraction=ever/live,current_fraction=now/live,future_covered=before/truth_n,
                             current_covered=future/truth_n,observed_proxy_mae=err/now,within_001=within/now))
    OUT.mkdir()
    calibration()
    for key,data in (("metrics",table),("seeds",details),("paired",paired),("shapley",factors),
                     ("family_pos",families),("strata",strata),("timing",times),("evidence",coverage)):
        save(key,data)
    total=sum(k["n"] for k in times)
    summary=dict(stage="P3.2X",role="development diagnostics only",parent=q["parent"],panel=q["panel"],
                 policies=digest(R/"xplan.json"),n=256,valid=val.sum(0).tolist(),seeds=SEEDS,
                 ordinary=list(FIELDS[:6]),privileged=[k for k in FIELDS if ACCESS[k]=="oracle"],
                 trajectories=total,substeps=total*180,exact_replay=15*256,violations=0,
                 peak={k:max(row[k] for row in times) for k in ("force","torque","momentum")},astra_calls=0)
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print("OK",summary,flush=True)


if __name__=="__main__":
    main()
