"""Independent offline audit of P3.2. Python + NumPy only, no raw labels, GPU or network."""
from pathlib import Path
from datetime import datetime
from statistics import mean
from collections import Counter
import hashlib
import csv
import json
import math
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
SRC=Path(__file__).resolve().parent
R=ROOT/"results/amd_v03_p32"
ARMS=("R","D","T")
SEEDS=tuple(range(42,47))
TIMES=("before","at","after4","after8","after16","end")
SCHEMES=("record","write","record_r","write_r","record_zero","write_zero","frame","common",
         "record_exact","write_exact","record_q","write_q","late_record","late_write")


def read(p):
    return json.loads((R/p).read_text(encoding="utf8"))


def get(phase,kind,seed):
    return read(f"{phase}/{kind}_{seed}.json")["result"]


def rows(name):
    with (R/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same(a,b,eps=1.e-10):
    assert math.isclose(float(a),float(b),rel_tol=eps,abs_tol=eps),(a,b)


def check_files():
    files=set()
    for line in (R/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        h,f=line.split("  ",1)
        path=(ROOT/f).resolve()
        assert path.is_relative_to(ROOT.resolve()) and path not in files and path.is_file(),f
        assert sha(path)==h,f
        files.add(path)
    required={f.resolve() for f in R.rglob("*") if f.is_file() and f.name!="SHA256SUMS"}
    required.update(f.resolve() for f in SRC.glob("*.py"))
    assert required<=files,required-files
    return len(files)


def check_control():
    audit=get("audit","audit",42)
    assert audit["status"]=="PASS" and audit["inputs"]["legacy_parity"] and len(audit["inputs"]["models"])==15
    assert audit["inputs"]["lock"]==sha(R.parent/"amd_v03_p31/lock.json")
    m=audit["mechanics"]
    assert all(m[k] for k in ("one_scatter","parallel","removed","contact_separate","permutation","ancestry","zero_message_after_cut"))
    assert m["local_split"]==[100,101] and m["inactive_force"]==0.
    assert m["bridge_loads"][0]>m["bridge_loads"][1]>m["bridge_loads"][2]==0.
    limits=audit["reference"]["limits"]
    for val,peak in zip(limits,audit["reference"]["fp32"]):
        same(val,max(8*peak,32*np.finfo(np.float32).eps))
    for x in get("invariant-strict","invariant",42)["assertions"]:
        assert x["shadow_gap"]==x["future_gap"]==x["same_first_step"]==x["inactive_second_force"]==0.
        assert min(x["ledger_disagreements"],x["after_break_gap"],x["changed_k"],x["changed_event"])>0.
    probe=get("speed-strict","speed",42)
    assert probe["fastest"]==64 and probe["comparisons"][-1]["repeat"]["max"]==0.
    assert probe["rows"][-1]["delta_vs_16"]["end_mask"]==0
    for key,v in get("bench-r1","benchFit",42)["profile"].items():
        for name in ("eager","graph"):
            stats=v[name]
            same(stats["examples"]/stats["wall_s"],stats["rate"])
        same(v["speedup"],v["graph"]["rate"]/v["eager"]["rate"])
    assert all(x["bitwise_equal"] for x in get("ref-copy","generate",1)["paired_copy"])
    checker=get("metric-check","diagCheck",42)
    assert checker["no_test"] and checker["component_parity"]==48 and checker["finite"]
    assert set(checker["schemes"])==set(SCHEMES)
    return limits


def check_freeze():
    freeze=read("freeze.json")
    panel=read("panel.json")
    assert freeze["seeds"]==list(SEEDS) and freeze["arms"]==list(ARMS)
    assert len(freeze["weights"])==30 and len(freeze["train_data"])==80
    assert freeze["at"]<read("test-data/queue.json")["registered"]<panel["at"]<read("score/queue.json")["registered"]
    assert read("tune/queue.json")["finished"]<freeze["at"] and read("metric-check/queue.json")["finished"]<freeze["at"]
    assert panel["freeze_hash"]==sha(R/"freeze.json")
    assert len(panel["files"])==20 and not set(panel["files"])&set(freeze["train_data"])
    for rel,value in freeze["programs"].items():
        n=Path(rel).name
        if n=="launch.py":
            f=SRC.parent/"v3_p2"/n
        elif n=="attention.json":
            f=R.parent/"amd_v03_p31"/n
        elif rel.startswith("src/"):
            f=SRC/n
        else:
            f=ROOT/"docs"/n
        assert sha(f)==value,f
    total=0
    refs={}
    for i in range(16):
        phase="ref-base" if i==0 else "ref-copy" if i==1 else "ref-data" if i<=10 else "test-data"
        r=get(phase,"generate",i)
        assert len(r["files"])==4 and sum(r["modes"])==64
        seen=panel["files"] if i>=11 else freeze["train_data"]
        for f in r["files"]:
            assert seen[f["name"]]==f["sha"] and f["name"] not in refs
            refs[f["name"]]=f["sha"]
        total+=sum(r["modes"])
        if i>=11:
            assert r["at"]>freeze["at"] and r["group"]=="test"
    assert total==1024 and len(refs)==64
    assert all(sum(get("test-data","generate",i)["modes"][j] for i in range(11,15))==64 for j in range(4))
    assert get("test-data","generate",15)["modes"]==[16]*4
    for j in range(9):
        r=get("cache-base" if not j else "cache","cache",j)
        for f in r["files"]:
            assert freeze["train_data"][f["name"]]==f["sha"]
    for arm in ARMS:
        for seed in SEEDS:
            tag=f"{arm}_{seed}"
            fit=get("fit","fit"+arm,seed)
            assert fit["weights"]==freeze["weights"][tag+".pt"]
            assert fit["backbone"]==get("audit","audit",42)["inputs"]["models"][tag+".pt"]
            assert not fit["smoke"]
            assert [v["epochs"] for v in fit["stages"]]==[12,16,8]
            for v in fit["stages"]:
                assert v["windows"]==v["epochs"]*4096 and v["updates"]*v["bs"]==v["windows"]
                assert min(v["curve"],key=lambda r:r[2])[0]==v["best_epoch"]
            t=get("tune","tune"+arm,seed)
            assert t["fit_hash"]==fit["weights"] and t["final_hash"]==freeze["weights"][tag+".json"]
            cal=t["calibration"]
            assert cal["scale"]==cal["scales"][int(np.argmin(cal["losses"]))]
            for opt in cal["options"]:
                x=opt["ratios"]
                same(opt["criteria"],.45*x[3]+.45*x[4]+.1*x[5]+2*max(0,x[0]-1.01))
            assert min(cal["options"],key=lambda z:z["criteria"])["threshold"]==t["settings"]["threshold"]
            for key,solver in t["release"].items():
                gram=np.array(solver["gram"])
                rhs=np.array(solver["rhs"])
                reg=np.maximum(np.diag(gram),1.)*.05+.0001
                coef=np.linalg.solve(gram+np.diag(reg),rhs)
                limits=np.array([.12,.25,.25,.25])
                np.testing.assert_allclose(np.clip(coef,-limits,limits),solver["beta"],atol=1e-6)
                assert solver["count"]==64*180*1600*2
    return freeze


def check_rollouts(freeze,limits):
    residuals=[]
    n=0
    for a in ARMS:
        for s in SEEDS:
            schemes=[]
            for phase in ("score","diag"):
                r=get(phase,phase+a,s)
                assert r["model_sha"]==freeze["weights"][f"{a}_{s}.pt"]
                assert r["panel_sha"]==sha(R/"panel.json") and not r["oracle"]
                assert r["nominal"]==256 and r["low"]==64
                assert r["settings"]==get("tune","tune"+a,s)["settings"]
                schemes+=r["schemes"]
                assert [g["offset"] for g in r["groups"]]==[0,64,128,192,256]
                for g in r["groups"]:
                    assert set(g["branches"])==set(r["schemes"])
                    for name,z in g["branches"].items():
                        n+=z["n"]
                        assert z["finite"] and z["n"]==64 and not any(z["violations"])
                        assert z["wall_s"]>0 and z["gpu_ms"]>0
                        assert (z["active_refinements"]>0)==name.endswith("_q")
                        assert z["first_tokens"]>=6400 and z["last_tokens"]>=z["first_tokens"]
                        if "record" in name:
                            assert z["first_tokens"]==z["last_tokens"]
                        residuals.append(z["residual"])
            assert sorted(schemes)==sorted(SCHEMES)
    assert n==67200
    maxima=np.max(residuals,axis=0)
    assert (maxima<=np.array(limits)).all()
    return n,maxima

def resources():
    phases=rows("account/queues")
    receipts=rows("account/leases")
    usage=read("account/usage.json")
    assert usage["script_sha"]==sha(SRC/"account32.py")
    assert len(receipts)==usage["leases"] and usage["no_overlap"]
    assert {v["phase"] for v in phases}=={p.parent.name for p in R.glob("*/queue.json")}
    assert all(len(x["probes_sha"])==64 for x in receipts)
    intervals={}
    used=0.
    for row in phases:
        phase=row["phase"]
        q=read(phase+"/queue.json")
        assert q["astra_calls"]==0 and q["registered"]<q["finished"]
        assert 2*q["workers"]==len(q["leases"])
        assert int(row["done"])==sum(j["status"]=="done" for j in q["jobs"])
        same(q["wall_s"],row["dispatch_s"])
        if phase not in ("bench","invariant"):
            assert all(x["status"]=="done" for x in q["jobs"]) and not any(q["codes"].values())
        else:
            assert len(q["jobs"])==1 and q["jobs"][0]["status"]=="failed"
        seconds=0.
        for name,code in q["codes"].items():
            lk,rl=sorted((v for v in q["leases"] if v["worker"]==name),key=lambda z:z["kind"])
            assert lk["kind"]=="lock" and rl["kind"]=="release" and rl["code"]==code
            assert lk["at"]<rl["at"] and rl["seconds"]>0 and lk["gpu"]==rl["gpu"]
            for value in (lk["before"],lk["after"]):
                assert not value["process"] and not value["reserved"] and value["memory"]<512
                assert value["load"]<=10 and value["uuid"]==lk["uuid"]
            if lk["gpu"] not in q["eligible"] and not code:
                more=read(f"{phase}/{name}_recheck.json")
                assert len(more["samples"])==2
                assert all(v["uuid"]==lk["uuid"] and not v["process"] and not v["reserved"] for v in more["samples"])
            measured=[z for z in receipts if z["worker"]==name]
            assert len(measured)==1 and measured[0]["start"]==lk["at"] and measured[0]["end"]==rl["at"]
            same(measured[0]["seconds"],rl["seconds"])
            intervals.setdefault(lk["uuid"],[]).append((lk["at"],rl["at"]))
            seconds+=rl["seconds"]
        for j in q["jobs"]:
            if j["status"]=="done":
                z=read(phase+"/"+j["name"]+".json")
                assert j["worker"]==z["worker"] and j["slot"]==z["slot"] and z["elapsed"]>0
        same(seconds,row["gpu_s"])
        used+=seconds
    for seq in intervals.values():
        seq.sort()
        assert all(a[1]<=b[0] for a,b in zip(seq,seq[1:]))
    same(used/3600,usage["gpu_hours"])
    assert usage["nonzero"]==sum(int(v["code"])!=0 for v in receipts)
    assert usage["scored_substeps"]==15*320*(12*180+2*128)
    return usage


def paired():
    summary=read("tables/summary.json")
    assert summary["frozen"]==sha(R/"freeze.json") and summary["panel"]==sha(R/"panel.json")
    assert summary["seed"]==2026122732 and summary["bootstrap"]==10000
    denom={(z["group"],z["origin"]):z for z in rows("tables/denominators")}
    families=rows("tables/paired_families")
    pairs={(r["arm"],r["h"]):r for r in rows("tables/paired") if r["left"]=="write" and r["right"]=="record" and r["metric"]=="pos"}
    scores=rows("tables/metrics")
    seeds=rows("tables/seeds")
    lookup={(x["arm"],x["group"],x["branch"],x["h"]):x for x in scores}
    draws=np.random.default_rng(2026122732).integers(0,256,size=(10000,256))
    outcomes={}
    for arm in ARMS:
        for h in TIMES:
            r=pairs[arm,h]
            items=[z for z in families if z["arm"]==arm and z["h"]==h]
            assert len(items)==int(r["n"])==int(denom["test","19"][h])
            observed=np.full(256,np.nan)
            for row in items:
                k=int(row["family"])
                assert np.isnan(observed[k])
                same(float(row["write"])-float(row["record"]),row["delta"])
                observed[k]=float(row["delta"])
            assert np.isfinite(observed).sum()==len(items)
            # Reconstruct distribution by direct indexing, not the count-matrix code in analysis32.
            d=np.nanmean(observed[draws],axis=1)
            lo,hi=np.nanquantile(d,[.025,.975])
            same(r["delta"],np.nanmean(observed),1.e-11)
            same(lo,r["lo"],1.e-11)
            same(hi,r["hi"],1.e-11)
            same(r["relative"],float(r["delta"])/float(lookup[arm,"test","record",h]["pos"]))
            assert int(r["family_wins"])==int((observed<0.).sum())
            a=[x for x in seeds if x["arm"]==arm and x["h"]==h and x["branch"]=="record"]
            b=[x for x in seeds if x["arm"]==arm and x["h"]==h and x["branch"]=="write"]
            assert int(r["seed_wins"])==sum(float(x["pos"])<float(y["pos"]) for x,y in zip(b,a))
        g=dict(pre=float(pairs[arm,"before"]["relative"])<=.02,
               after8=float(pairs[arm,"after8"]["hi"])<0,after16=float(pairs[arm,"after16"]["hi"])<0)
        g["pass"]=all(g.values())
        outcomes[arm]=g
        for b in SCHEMES:
            late=b.startswith("late")
            for h in TIMES:
                n=int(denom["test","32" if late else "19"][h])
                if not n:
                    continue
                s=[r for r in seeds if r["arm"]==arm and r["branch"]==b and r["h"]==h]
                assert sorted(int(r["seed"]) for r in s)==list(SEEDS)
                total=lookup[arm,"test",b,h]
                assert int(total["n"])==n
                for k in ("pos","vel","block","f1","nll","actual_cc","ledger_cc","cc_error"):
                    if all(x[k] for x in s):
                        same(mean(float(x[k]) for x in s),total[k])
                if b.startswith("record") or b=="late_record":
                    assert float(total["physical_removed"])==0.
                else:
                    same(total["pred_fractures"],total["physical_removed"])
    for x in rows("tables/timeline"):
        if x["frame"]=="64":
            for name in ("record","write"):
                same(x[name+"_pos"],lookup[x["arm"],"test",name,"end"]["pos"],1e-8)
    assert outcomes==summary["gates"]
    passed=[a for a in ARMS if outcomes[a]["pass"]]
    assert passed==summary["passed_arms"]
    assert summary["verdict"]==("ALL_PASS" if len(passed)==3 else "PARTIAL" if passed else "STOP")
    return summary


def main(hashes=True):
    if not __debug__:
        raise RuntimeError("Run without -O")
    count=check_files() if hashes else 0
    limits=check_control()
    freeze=check_freeze()
    n,peak=check_rollouts(freeze,limits)
    usage=resources()
    verdict=paired()
    assert n==usage["scored_rollouts"]==verdict["trajectories"]
    np.testing.assert_allclose(peak,verdict["max_residuals"])
    print(f'PASS {count} files, 15 paired models, {n} trajectories, {usage["leases"]} leases, '
          f'{usage["gpu_hours"]:.4f} GPU h, 10000 bootstraps, P3.2={verdict["verdict"]}, passed={verdict["passed_arms"]}')


if __name__=="__main__":
    main()
