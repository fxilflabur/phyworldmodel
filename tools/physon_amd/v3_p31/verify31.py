"""Audit a P3.0/P3.1 archive with NumPy, including an independent family bootstrap.
No model invocation, labels, CUDA or network are needed.
"""
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean,median

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
SRC=Path(__file__).resolve().parent
R=ROOT/"results/amd_v03_p31"
PLAN=ROOT/"docs/P3-first-matrix.json"
SEEDS=(42,43,44,45,46)
ARMS=("AP","F","R","D","G","T")


def js(p):
    return json.loads((R/p).read_text(encoding="utf8"))


def rows(p):
    with (R/(p+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same(a,b,tol=1e-10):
    if not math.isclose(float(a),float(b),rel_tol=tol,abs_tol=tol):
        raise AssertionError((a,b))


def manifest():
    files=set()
    for entry in (R/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        h,f=entry.split("  ",1)
        file=(ROOT/f).resolve()
        assert file.is_relative_to(ROOT.resolve()) and file not in files and file.is_file()
        assert digest(file)==h,f
        files.add(file)
    required={x.resolve() for x in R.rglob("*") if x.is_file() and x.name!="SHA256SUMS"}
    required.update(x.resolve() for x in SRC.glob("*.py"))
    assert required<=files,required-files
    return len(files)


def job(phase,stem):
    return js(f"{phase}/{stem}.json")["result"]


def leases():
    queues=rows("account/queues")
    check=js("account/usage.json")
    records=rows("account/leases")
    assert len(queues)==check["queues"] and len(records)==check["n_leases"]
    assert check["astra_calls"]==0 and check["no_overlap"] and check["checked_weights"]==len(js("lock.json")["weights"])
    assert set(q["phase"] for q in queues)=={f.parent.name for f in R.glob("*/queue.json")}
    seen={}
    for d in queues:
        name=d["phase"]
        q=js(name+"/queue.json")
        assert q["astra_calls"]==0 and len(q["leases"])==q["workers"]*2 and len(q["codes"])==q["workers"]
        assert q["registered"]<q["finished"] and q["wall_s"]>0
        same(d["wall_s"],q["wall_s"])
        assert int(d["completed"])==sum(j["status"]=="done" for j in q["jobs"])
        sec=0.
        for worker,code in q["codes"].items():
            lock,release=sorted((z for z in q["leases"] if z["worker"]==worker),key=lambda x:x["kind"])
            assert lock["kind"]=="lock" and release["kind"]=="release" and code==release["code"]
            assert release["seconds"]>0 and lock["gpu"]==release["gpu"] and lock["at"]<release["at"]
            for sample in ("before","after"):
                x=lock[sample]
                assert x["uuid"]==lock["uuid"] and not x["process"] and not x["reserved"] and x["memory"]<512 and x["load"]<=10
            if lock["gpu"] not in q["eligible"] and not code:
                extra=js(f"{name}/{worker}_recheck.json")
                assert len(extra["samples"])==2
                assert all(not v["process"] and not v["reserved"] and v["uuid"]==lock["uuid"] for v in extra["samples"])
            rr=[r for r in records if r["worker"]==worker]
            assert len(rr)==1 and rr[0]["start"]==lock["at"] and rr[0]["end"]==release["at"]
            same(rr[0]["seconds"],release["seconds"])
            seen.setdefault(lock["uuid"],[]).append((lock["at"],release["at"]))
            sec+=release["seconds"]
        same(d["lease_s"],sec)
        for j in q["jobs"]:
            if j["status"]=="done":
                rec=js(f"{name}/{j['name']}.json")
                assert rec["slot"]==j["slot"] and j["worker"]==rec["worker"]
                assert j["started"]<j["finished"] and rec["elapsed"]>0
    for times in seen.values():
        times.sort()
        assert all(x[1]<=y[0] for x,y in zip(times,times[1:]))
    same(sum(float(r["seconds"]) for r in records)/3600.,check["gpu_hours"])
    assert sum(int(r["code"])!=0 for r in records)==check["nonzero"]
    return check


def interfaces():
    p=js("preflight.json")
    assert p["artifacts"]==[55,15] and p["corrupt_future_raw"]==24
    assert p["topology"]==dict(edges=15130,intra=8200,cross=6930,pairs=342,center=2952,unique=True)
    assert p["mechanics"]["parallel_survived"] and p["mechanics"]["bridge_removed"] and p["mechanics"]["last_bond_removed"]
    assert p["mechanics"]["opposite_residual"]<1e-12 and p["mechanics"]["servo_error"]<1e-12
    assert p["plan_hash"]==digest(PLAN) and p["protocol_hash"]==digest(ROOT/"docs/PROTOCOL-v0.3-P31.md")
    assert p["coarse_sha"]==json.loads((R.parent/"amd_v03_p2/dataset.json").read_text(encoding="utf8"))["files"]["coarse.pt"][1]
    assert js("interfaces/queue.json")["jobs"][0]["status"]=="failed"
    for phase in ("interfaces-r1","interfaces-final"):
        v=job(phase,"wiring_42")
        assert len(v["restored"])==5 and len(v["controls"])==25
        assert v["parity"]["fp32_max"]<1.e-5 and v["parity"]["grad_max"]<1.e-6
        for x in v["controls"].values():
            assert x["future"]==x["aux"]==x["bypass"]==0.
            assert x["readout_delta"]>0 and x["action_delta"]>0
            assert x["order_delta"]<1.e-6 and x["full_error"]<1.e-5
    recipe=js("recipe.json")["arms"]
    assert js("attention.json")==job("kernel","benchKernel_42")["selected"]
    assert len(set(x["sample_id_sha256"] for x in recipe.values()))==1
    assert js("pilotpass.json")["status"]=="PASS"
    for arm in ARMS[1:]:
        p=job("pilot",f"pilot{arm}_42")
        assert p["epochs"]==2 and p["pilot"] and p["train_windows"]==3840 and p["updates"]==8
        assert all(math.isfinite(v) for v in p["dev"])
        for z in job("bench",f"bench{arm}_42")["eager"]:
            assert z["micro"]*z["accumulate"]==608 and z["reps"]==len(z["cuda_ms"])
            same(z["windows"]/z["wall_s"],z["samples_per_s"])


def verify_lock(lock):
    choice=js("choice.json")
    assert digest(R/"fit/queue.json")==choice["fit_queue"]
    assert digest(R/"choice.json")==lock["choice_sha"]
    panel=js("panel.json")
    generator=job("generate","generate_42")
    assert choice["at"]<lock["at"]<generator["at"]<panel["at"]<js("score/queue.json")["registered"]
    assert panel["at"]<js("cost/queue.json")["registered"]
    assert digest(R/"lock.json")==generator["lock_sha"]==panel["lock_sha"]
    assert generator["modes"]==[64]*4 and generator["families"]==panel["families"]==panel["sha_n"]==256
    assert [generator["mat_seed_start"],generator["mat_seed_stop"],generator["schedule_seed"]]==[930000,930256,2026122619]
    assert generator["shared_prefix"]==panel["paired_prefix"]==24 and panel["n_test_origins"]==1280
    assert lock["gates"]==json.loads(PLAN.read_text(encoding="utf8"))["proposed_T_promotion"]
    for name,h in lock["programs"].items():
        file=Path(name).name
        if file=="launch.py":
            path=SRC.parent/"v3_p2"/file
        elif file in ("recipe.json","attention.json"):
            path=R/file
        else:
            path=SRC/file if name.startswith("src/") else ROOT/"docs"/file
        assert digest(path)==h,name
    for phase in ("score","cost","generate"):
        q=js(phase+"/queue.json")
        assert all(v==0 for v in q["codes"].values()) and all(j["status"]=="done" for j in q["jobs"])
        assert all(q["sources"][Path(k).name]==v for k,v in lock["programs"].items())
    ordering={}
    means={}
    counts={}
    for arm in lock["arms"]:
        vals=[]
        for seed in SEEDS:
            rec=job("now" if arm=="Tnow" else "fit",f"fit{arm}_{seed}")
            assert rec["seed"]==seed and rec["arm"]==arm
            vals.append(rec["dev"][-1])
            assert lock["weights"][f"{arm}_{seed}.pt"]==rec["weights_sha" if arm!="AP" else "model_hash"]
            if arm!="AP":
                assert rec["batch"]==608 and rec["epochs"]==48 and rec["updates"]==1440
                assert rec["train_windows"]==875520 and len(rec["trace"])==48
                assert rec["order_hash"]==ordering.setdefault(seed,rec["order_hash"])
                assert [z["epoch"] for z in rec["validation"]]==list(range(4,49,4))
                best=min(rec["validation"],key=lambda x:x["dev"][-1])
                assert best["dev"]==rec["dev"] and best["epoch"]==rec["selected_epoch"]
                assert rec["ap_sha"]==lock["weights"][f"AP_{seed}.pt"]
                counts[arm]=rec["params"]
        means[arm]=mean(vals)
        if arm!="Tnow":
            same(means[arm],choice["dev_mean_h16"][arm])
    assert max(counts.values())/min(counts.values())<=1.05
    control=min(ARMS[:-1],key=means.get)
    assert lock["competitor"]==choice["competitor"]==control
    assert ("Tnow" in lock["arms"])==choice["diagnostic_Tnow"]==(means["T"]<=means[control]*1.02)
    return control

def verify_scores(lock,control):
    """Independent bootstrap via explicit repeated family indexing, not the online count matrix."""
    report=js("tables/summary.json")
    assert report["stage30"]=="PASS" and report["stage31"]=="COMPLETE"
    assert report["bootstrap_seed"]==2026122620 and report["resamples"]==10000
    assert report["model_lock_sha"]==digest(R/"lock.json") and report["panel_sha"]==digest(R/"panel.json")
    assert report["arms"]==lock["arms"] and report["competitor"]==control
    vectors={k:np.full((5,256,4),np.nan) for k in lock["arms"]}
    for z in rows("tables/family_errors"):
        old=vectors[z["arm"]][int(z["seed"])-42,int(z["family"])]
        assert np.isnan(old).all()
        old[:]=[float(z[m]) for m in ("pos8","pos16","vel16","com16")]
    stats={(z["arm"],int(z["h"]),z["metric"]):z for z in rows("tables/rollout")}
    assert len(stats)==len(vectors)*48
    for arm,v in vectors.items():
        assert np.isfinite(v).all() and np.min(v)>=0.
        for col,(h,metric) in enumerate(((8,"pos"),(16,"pos"),(16,"vel"),(16,"com"))):
            entry=stats[arm,h,metric]
            same(entry["mean"],v[:,:,col].mean())
            same(entry["p95"],np.quantile(v[:,:,col],.95,axis=1).mean())
        for j,seed in enumerate(SEEDS):
            z=job("score",f"score{arm}_{seed}")
            assert z["nonfinite"]==0 and z["origins"]==1280 and z["panel_sha"]==report["panel_sha"]
            assert z["checks"]["integration_max"]<1.e-6
            for m,n in enumerate(((7,0),(15,0),(15,1),(15,2))):
                same(v[j,:,m].mean(),z["mean"][n[0]][n[1]])
            assert len(z["metrics_sha"])==64
        for metric,k in zip(("pos","vel","com"),range(3)):
            for h in range(1,17):
                avg=mean(job("score",f"score{arm}_{s}")["mean"][h-1][k] for s in SEEDS)
                same(avg,stats[arm,h,metric]["mean"])
    t,b=vectors["T"],vectors[control]
    delta=t-b
    sample=np.random.default_rng(2026122620).integers(0,256,(10000,256))
    draws=delta[:,:,1].mean(0)[sample].mean(1)
    ci=np.percentile(draws,[2.5,97.5])
    for a,h in zip(ci,report["metrics"]["h16_ci"]):
        same(a,h,1.e-12)
    reduced=1.-t[:,:,1].mean()/b[:,:,1].mean()
    avgdiff=delta[:,:,1].mean()
    win=int((delta[:,:,1].mean(1)<0).sum())
    sc=int((delta[:,:,1].mean(0)<0).sum())
    p95=np.quantile(t[:,:,1],.95,axis=1).mean()/np.quantile(b[:,:,1],.95,axis=1).mean()
    ratios=t.mean((0,1))/b.mean((0,1))
    for k,z in dict(h16_reduction=reduced,h16_mean_difference=avgdiff,wins=win,better_scenes=sc,h8_ratio=ratios[0],
                    velocity_ratio=ratios[2],p95_ratio=p95,com16=t[:,:,3].mean(),nonfinite=0).items():
        same(z,report["metrics"][k])
    times=rows("tables/timing")
    assert len(times)==4*len(vectors)
    raw={}
    for seed in SEEDS:
        c=job("cost",f"cost_{seed}")
        assert len(c["times"])==4*len(vectors)
        for a in c["times"]:
            assert a["parity"]<=1e-5 and a["peak_alloc_mib"]>0
            assert len(a["host_ms"])==(32 if a["batch"]==32 else 64)
            assert a["reps"]==len(a["cuda_ms"])==len(a["host_ms"])
            same(median(a["host_ms"]),a["p50_ms"])
            same(np.quantile(a["host_ms"],.95),a["p95_ms"])
            same(a["peak_alloc_mib"]+a["shared_mib"],a["total_peak_mib"])
            raw[a["arm"],a["mode"],a["batch"],seed]=a
    for rec in times:
        key=(rec["arm"],rec["mode"],int(rec["batch"]))
        for col in ("p50_ms","p95_ms","cuda_p50_ms","peak_alloc_mib","total_peak_mib"):
            same(rec[col],median(raw[(*key,s)][col] for s in SEEDS))
        for metric,col in [("memory_ratio","peak_alloc_mib"),("latency_ratio","p50_ms")]:
            z=median(raw[(*key,s)][col]/raw[(control,key[1],key[2],s)][col] for s in SEEDS)
            same(rec[metric],z)
            if key==("T","graph",32):
                same(z,report["metrics"][metric])
    guard=report["metrics"]
    tests=dict(min_gain=reduced>=.05,ci=ci[1]<0,winning_seeds=win>=4,pos8=ratios[0]<=1.02,
         vel16=ratios[2]<=1.02,p95=p95<=1.05,com=t[:,:,3].mean()<=1e-6,finite=True,
         latency=guard["latency_ratio"]<=1.5,memory=guard["memory_ratio"]<=1.5)
    assert report["passed"]==tests
    scientific=all(v for k,v in tests.items() if k not in ("latency","memory"))
    assert scientific==report["scientific_pass"]
    assert report["verdict"]==("PROMOTE_T" if all(tests.values()) else ("T_RESEARCH_ONLY" if scientific else "KEEP_NON_T"))
    assert report["selected"]==("T" if all(tests.values()) else control)
    for row in rows("tables/history"):
        arm,idx=row["arm"],int(row["h"])-1
        runs=[job("score",f"score{arm}_{s}") for s in SEEDS]
        j=("truncate","shuffle","clock").index(row["intervention"])
        same(mean(v["shift"][idx][j] for v in runs),row["changed_pos_mean"])
        if arm in ("AP","R","F","Tnow"):
            same(row["changed_pos_max"],0.)
    for row in rows("tables/action"):
        arm,idx=row["arm"],int(row["h"])-1
        runs=[job("score",f"score{arm}_{s}") for s in SEEDS]
        for col,k in [("response_pred",0),("response_true",1),("mean",2)]:
            same(mean(v["intervention"][idx][k] for v in runs),row[col])
        assert float(row["response_true"])>0
    return report


def main(hashes=True):
    if not __debug__:
        raise RuntimeError("Run without -O")
    n=manifest() if hashes else 0
    interfaces()
    lock=js("lock.json")
    best=verify_lock(lock)
    use=leases()
    out=verify_scores(lock,best)
    print(f'PASS archive={n} files, devices={use["n_leases"]} leases, gpu_h={use["gpu_hours"]:.5f}, '
          f'P3.0=PASS, P3.1={out["verdict"]}, validation comparator={best}, '
          f'256 families x 5 starts x 5 seeds, 10000 paired resamples')


if __name__=="__main__":
    main()
