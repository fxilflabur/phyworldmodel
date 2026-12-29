"""Independent FT26 CPU audit of paired sufficient statistics. Needs only NumPy."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import os

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name,"1")
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
RESULT=REPO/"results/amd_v04_uncertainty26"
SEAL="cee57da80188b66f7daa0aed617ea1866f70e284cce50f511379108231ffb80c"
NAMES=("H0","H1","H2","H3","direct","map","decision")
PANELS={"notch":256,"base":64,"joint":64,"blank":32,"swap":64,"wrong":64,"held":256,"pulse":256}
PRIOR=np.asarray([.15,.45,.20,.20])
BOOT=50000
if not __debug__:
    raise RuntimeError("Assertions are required")


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def check_sources():
    assert sha(RESULT/"seal.json")==SEAL
    seal=read(RESULT/"seal.json")
    assert seal["bootstrap"]==BOOT and seal["seeds"]==list(range(101,109))
    for name,digest in seal["files"].items():
        f=(REPO/"docs" if name.endswith(".md") else HERE)/name
        assert hashlib.sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==digest,name
    assert sha(RESULT/"rule.json")==seal["calibration"]
    rule=read(RESULT/"rule.json")
    assert np.array_equal(PRIOR,seal["prior"]) and rule["second"]
    assert min(rule["grid"],key=lambda r:r["brier"])["inverse"]==seal["inverse"]==4
    assert max(rule["grid"],key=lambda r:r["f1"])["inverse"]==seal["decision"]==512
    return seal


def columns(schema):
    return ["seed","family","twin"]+[name+"_"+str(i) for name,dims in sorted(schema.items())
             for i in range(math.prod(dims))]


def load_panel(panel):
    n=PANELS[panel]
    schema=read(RESULT/"schema.json")
    with gzip.open(RESULT/"metrics"/(panel+".csv.gz"),"rt",encoding="ascii") as f:
        assert next(csv.reader([f.readline()]))==columns(schema)
        raw=np.loadtxt(f,delimiter=",",dtype=np.float64)
    assert raw.shape==(8*n*2,len(columns(schema))) and np.isfinite(raw).all()
    indices=np.indices((8,n,2)).reshape(3,-1).T
    indices[:,0]+=101
    assert np.array_equal(raw[:,:3],indices)
    d={}
    k=3
    for name,dims in sorted(schema.items()):
        stop=k+math.prod(dims)
        d[name]=raw[:,k:stop].reshape(8,n,2,*dims)
        k=stop
    return d


def probability(d,inverse):
    score=np.log(PRIOR)-inverse*(d["costs"]-d["costs"].min(-1,keepdims=True))
    w=np.exp(score-score.max(-1,keepdims=True))
    w/=w.sum(-1,keepdims=True)
    w[d["mass"]<1]=[1,0,0,0]
    return w


def pick(v,k):
    return np.take_along_axis(v,k[...,None],axis=-1)[...,0]


def validate(d,panel):
    assert np.all(d["valid"]>0) and np.all(d["total"]>=d["valid"])
    assert np.all(d["tp"]<=d["same"]) and np.all(d["same"]<=np.minimum(d["pred"],d["truth"]))
    assert np.array_equal(d["truth"],np.broadcast_to(d["truth"][...,0:1],d["truth"].shape))
    assert np.allclose(d["leakage"],d["initial"]+d["earlier"]+d["dynamic"],atol=2.e-10)
    assert np.all(d["support"]+1.e-7>=d["hard"]) and (d["leakage"]>=0).all()
    for name,t in (("weights",4.),("sharp",512.)):
        expected=probability(d,t)
        assert np.allclose(d[name],expected,rtol=2.e-6,atol=5.e-7),name
        assert np.array_equal(d[name].argmax(-1),expected.argmax(-1)),name
    for name in ("gram","unfiltered"):
        mat=d[name]
        assert np.array_equal(mat,mat.swapaxes(-1,-2)) and (np.linalg.eigvalsh(mat)>=-1.e-7).all()
        errors=d["truth"][...,:4]+d["pred"][...,:4]-2*d["same"][...,:4]
        if name=="unfiltered":
            errors+=d["excluded"][...,:4]
        assert np.array_equal(mat.diagonal(axis1=-1,axis2=-2),errors)
    if panel=="blank":
        assert not d["mass"].any() and (d["weights"][...,0]==1.).all()
    else:
        assert np.all(d["mass"]>=1.)


def brier(mat,w):
    return np.einsum("...i,...ij,...j->...",w,mat,w)


def tail(x):
    cases=x.mean(0).ravel()
    k=math.ceil(len(cases)/10)
    return float(np.sort(cases)[-k:].mean())


def change(before,after):
    return float(1.-after/before)


def infer(d,panel):
    validate(d,panel)
    indices={name:np.full_like(d["valid"],i,dtype=np.int64) for i,name in enumerate(NAMES[:5])}
    indices.update(map=d["weights"].argmax(-1),decision=d["sharp"].argmax(-1))
    active="decision" if panel in ("held","pulse") else "map"
    branch={}
    for name,k in indices.items():
        m={field:pick(d[field],k) for field in ("truth","pred","tp","same","premature","excluded","offset",
                                          "time_error","position","last","leakage","dynamic","initial","earlier",
                                          "support","hard","gap_fp","gap_fn","impulse","kinetic","momentum",
                                          "spin","live_missed","live_lost")}
        branch[name]=m
    stats={}
    for name,m in branch.items():
        sums={k:float(z.sum()) for k,z in m.items()}
        row={k:float(z.mean()) for k,z in m.items()}
        for key in ("truth","pred","tp","same","premature","excluded"):
            row[key]=int(sums[key])
        denom=sums["truth"]+sums["pred"]
        row.update(f1=2*sums["tp"]/denom,untimed=2*sums["same"]/denom,
                   error_when_matched=sums["time_error"]/max(1.,sums["same"]),
                   signed_when_matched=sums["offset"]/max(1.,sums["same"]),
                   support_tail=tail(m["support"]),support_p95=float(np.quantile(m["support"].mean(0),.95)))
        stats[name]=row
    weights=dict(fixed=np.broadcast_to(PRIOR,d["weights"].shape),optical=d["weights"],sharp=d["sharp"])
    prob={}
    for field,mass in (("gram","valid"),("unfiltered","total")):
        totals={k:brier(d[field],w) for k,w in weights.items()}
        for name,k in indices.items():
            if name!="direct":
                totals[name]=pick(np.diagonal(d[field],axis1=-1,axis2=-2),k)
        prob[field]={key:float(z.sum()/d[mass].sum()) for key,z in totals.items()}
    route={}
    for name in ("map","decision"):
        k=indices[name]
        h=branch[name]
        h0=branch["H0"]
        h1=branch["H1"]
        hs=branch["H2"]
        weights_used=d["weights"] if name=="map" else d["sharp"]
        route[name]=dict(
             counts=np.bincount(k.flatten(),minlength=4).tolist(),changed_fraction=float((k!=1).mean()),
             physical_switch=float(pick(d["physical_from_center"],k).mean()),
             topology_switch=float((pick(d["graph_from_center"],k)>0).mean()),
             dynamic_switch=float((pick(d["dynamic_from_center"],k)>0).mean()),
             position_vs_H1=change(h1["position"].mean(),h["position"].mean()),
             position_vs_H2=change(hs["position"].mean(),h["position"].mean()),
             top_mass=float(weights_used.max(-1).mean()),
             effective_number=float((1./np.square(weights_used).sum(-1)).mean()),
             entropy=float(-(weights_used*np.log(weights_used.clip(1.e-30))).sum(-1).mean()),
             support_worse_vs_H0=int((h["support"].mean(0)>1.05*h0["support"].mean(0)).sum()),
             support_worse_vs_H1=int((h["support"].mean(0)>1.05*h1["support"].mean(0)).sum()),
             support_better_vs_H0=int((h["support"].mean(0)<.95*h0["support"].mean(0)).sum()),
             position_better_families=int((h["position"].mean((0,2))<h0["position"].mean((0,2))).sum()),
             position_worse_families=int((h["position"].mean((0,2))>h0["position"].mean((0,2))).sum()))
    mixture=dict(fixed_position=float(d["mean_fixed"].mean()),optical_position=float(d["mean_optical"].mean()),
                 best_possible=float(d["position"][...,:4].min(-1).mean()),
                 mean_weights=d["weights"].mean((0,1,2)).tolist(),mean_mass=float(d["mass"].mean()),
                 disagreements=float(d["future_disagree"].mean()),valid=int(d["valid"].sum()),
                 any_dispute=float((d["future_disagree"]>0).mean()))
    inverse={k:d[k].mean((0,1,2)).tolist() for k in ("material_mse","gap_brier","gap_count")}
    result=dict(families=PANELS[panel],scores=stats,probabilities=prob,routing=route,mixture=mixture,
                posterior=inverse,evaluated=active)
    return result,branch


def paired_statistics(d,branch,active):
    x=branch[active]
    # All numerators and denominators are resampled together. Keep sibling pairs intact.
    values=[x["tp"],x["truth"]+x["pred"],x["dynamic"],x["leakage"],x["position"],x["support"]]
    for arm in ("H0","H1","H2","map","direct"):
        ref=branch[arm]
        values.extend((ref["tp"],ref["truth"]+ref["pred"],ref["dynamic"],ref["leakage"],
                       ref["position"],ref["support"]))
    values.extend((brier(d["gram"],d["weights"]),brier(d["gram"],PRIOR),brier(d["gram"],d["sharp"]),
                   d["mean_optical"],d["mean_fixed"]))
    return np.stack(values,-1).mean(2)


def contrasts(x):
    v=np.moveaxis(x,-1,0)
    chosen=2*v[0]/v[1]
    out={}
    for i,arm in enumerate(("H0","H1","H2","map","direct")):
        j=6+6*i
        out["f1_"+arm]=chosen-2*v[j]/v[j+1]
        for p,key in enumerate(("dynamic","leakage","position","support")):
            out[key+"_"+arm]=1.-v[2+p]/v[j+2+p]
    out.update(brier_fixed=1.-v[-5]/v[-4],sharp_brier_fixed=1.-v[-3]/v[-4],
               mean_fixed=1.-v[-2]/v[-1])
    return out


def bootstrap(data,seed):
    rng=np.random.default_rng(seed)
    s,n,p=data.shape
    center=contrasts(data.sum((0,1)))
    individual=contrasts(data.sum(1))
    chunks=[]
    for start in range(0,BOOT,500):
        count=min(500,BOOT-start)
        a=rng.multinomial(s,np.full(s,1/s),size=count)
        b=rng.multinomial(n,np.full(n,1/n),size=count)
        matrix=(a[:,:,None]*b[:,None]).reshape(count,-1).astype(np.float64)
        chunks.append(matrix@data.reshape(s*n,p))
    samples=contrasts(np.concatenate(chunks))
    out={}
    for key,value in center.items():
        bounds=np.quantile(samples[key],[.0125,.9875])
        assert np.isfinite(bounds).all()
        out[key]=dict(estimate=float(value),ci=bounds.tolist(),positive=int((individual[key]>0).sum()),
                      per_seed=individual[key].tolist())
    return out


def gates(d,rows,comp):
    active=rows["evaluated"]
    central=rows["scores"][active]
    h0=rows["scores"]["H0"]
    h1=rows["scores"]["H1"]
    def improves(name,margin):
        z=comp[name]
        return z["estimate"]>=margin and z["ci"][0]>0 and z["positive"]>=6
    def support(ref):
        return central["support"]<=1.05*ref["support"] and central["support_tail"]<=1.05*ref["support_tail"]
    ok=central["position"]<=1.03*h0["position"] and support(h0)
    b=rows["probabilities"]["gram"]
    return dict(A=bool(improves("f1_H0",.010) and ok),
                B=bool(improves("dynamic_H0",.05) and ok and central["leakage"]<=h0["leakage"]),
                C=bool(improves("brier_fixed",.02) and b["optical"]<b["H0"]),
                D=bool(improves("position_H1",.02) and support(h1) and central["f1"]>=h1["f1"]-.005
                       and rows["routing"][active]["physical_switch"]>=.05))


def summarize():
    panels={name:load_panel(name) for name in PANELS}
    for name in ("costs","weights","sharp","mass","gap_count","material_mse","gap_brier","graph_from_center",
                 "dynamic_from_center","physical_from_center"):
        assert np.array_equal(panels["held"][name],panels["pulse"][name]),name
    assert np.array_equal(panels["swap"]["truth"],panels["wrong"]["truth"])
    summaries={}
    for name,d in panels.items():
        out,branches=infer(d,name)
        if name in ("notch","held","pulse"):
            stats=paired_statistics(d,branches,out["evaluated"])
            comp=bootstrap(stats,260311 if name=="notch" else 260312)
            out.update(intervals=comp,checks=gates(d,out,comp))
        summaries[name]=out
    a=panels["swap"]
    b=panels["wrong"]
    selected=lambda q:pick(q["position"],q["weights"].argmax(-1))
    contrast=dict(correct=float(selected(a).mean()),wrong=float(selected(b).mean()),
                  improved_families=int((selected(a).mean((0,2))<selected(b).mean((0,2))).sum()))
    primary=summaries["notch"]["checks"]
    recheck=dict(R1=summaries["held"]["checks"]["D"],R2=summaries["pulse"]["checks"]["D"])
    return dict(schema="ft26-statistics",seal=SEAL,panels=summaries,primary=primary,additional=recheck,
                swap_pair=contrast,iterations=BOOT,confidence=.975)


def audit_records(seal):
    batches=read(RESULT/"batches.json")
    matched=read(RESULT/"checks.json")
    assert matched["legacy"]["legacy"] and matched["legacy"]["brute_brier"]
    assert matched["restart"]["tamper_rejected"]
    assert [matched["restart"][f"branch{i}"] for i in range(4)]==[15]*4
    expected={}
    for panel,n in PANELS.items():
        stage="repeat" if panel in ("held","pulse") else "test"
        for start in range(0,n,64):
            expected[f"{stage}_{panel}_{start:04d}"]=min(n-start,64)
    assert set(batches)==set(expected)
    worst_res=0.
    worst_budget=0.
    for key,entry in batches.items():
        assert entry["name"]==key and entry["families"]==expected[key] and entry["lock"]==SEAL
        assert entry["immutable"] and entry["paired_action"]==key.startswith("repeat_")
        assert entry["seeds"]==seal["seeds"]==[r["seed"] for r in entry["audit"]]
        for report in entry["audit"]:
            assert report["violations"]==0 and report["branches"]==5
            worst_res=max(worst_res,report["ref"],report["residual"])
            worst_budget=max(worst_budget,report["budget_excess"])
    assert worst_res<=2.e-5 and worst_budget<=1.e-4
    fit=read(RESULT/"training.json")
    for stage in ("first","next"):
        source=RESULT/f"{stage}-inputs.json"
        assert sha(source)==seal["training"][stage]
        sets=read(source)
        assert [sum(row["batch"] for row in sets[k].values()) for k in ("train","dev")]==[4096,1024]
        assert [v["seed"] for v in fit[stage]]==seal["seeds"]
        for record in fit[stage]:
            assert record["sha"]==seal["weights"][stage][f'inverse_{record["seed"]}.pt']
            curve=record["curve"]
            assert len(curve)==32 and min(q["dev"] for q in curve)==record["best"]
            assert curve[record["selected"]-1]["dev"]==record["best"]
        old,mse,previous,now=np.mean([k["dev"][2:6] for k in fit[stage]],0)
        assert mse<old and now<previous
    jobs=read(RESULT/"compute.json")["jobs"]
    spans={}
    for job in jobs:
        assert job["gpu"] in (6,7) and job["rc"]==0 and job["samples"]
        assert job["end"]>job["acquired"]>=job["start"]
        spans.setdefault(job["gpu"],[]).append((job["acquired"],job["end"]))
    for rows in spans.values():
        rows.sort()
        assert all(a[1]<=b[0] for a,b in zip(rows,rows[1:]))
    assert set(seal["jobs"])<={v["job"] for v in jobs}
    count=sum(expected.values())*16
    return dict(predictions=count,continuations=count*5,residual=worst_res,budget=worst_budget,
                batches=len(batches),jobs=len(jobs))


def compare(actual,expected):
    if isinstance(actual,dict):
        assert set(actual)==set(expected)
        for k,v in actual.items():
            compare(v,expected[k])
    elif isinstance(actual,list):
        assert len(actual)==len(expected)
        for v,w in zip(actual,expected):
            compare(v,w)
    elif isinstance(actual,float):
        assert math.isclose(actual,expected,abs_tol=2.e-10,rel_tol=2.e-8),(actual,expected)
    else:
        assert actual==expected,(actual,expected)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Optional private package directory")
    opts=parser.parse_args()
    for line in (RESULT/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest,name=line.split("  ",1)
        target=(RESULT/name).resolve()
        assert target.is_relative_to(RESULT) and sha(target)==digest,name
    seal=check_sources()
    report=audit_records(seal)
    computed=summarize()
    compare(computed,read(RESULT/"summary.json"))
    if opts.archive:
        for line in (opts.archive/"SHA256SUMS").read_text(encoding="utf8").splitlines():
            digest,name=line.split("  ",1)
            f=(opts.archive/name).resolve()
            assert f.is_relative_to(opts.archive.resolve()) and sha(f)==digest,name
    print("FT26 verified",json.dumps(report,sort_keys=True))
    print("Primary",computed["primary"],"Separate confirmation",computed["additional"])
    for name in ("notch","held","pulse"):
        z=computed["panels"][name]
        x=z["scores"][z["evaluated"]]
        print(name,z["evaluated"],"F1",x["f1"],"position",x["position"],"dynamic",x["dynamic"])
    if (HERE/"risk"/"auditS.py").is_file():
        import sys
        sys.path.insert(0,str(HERE/"risk"))
        import auditS
        auditS.main()


if __name__=="__main__":
    main()
