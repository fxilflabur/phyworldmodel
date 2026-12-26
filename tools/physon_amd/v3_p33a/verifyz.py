"""Offline verification of the frozen spatial comparisons and training data. No GPU or network."""
from pathlib import Path
import sys
import csv
import json
import numpy as np

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
ROOT=TOP/"results/amd_v03_p33a"
sys.path.insert(0,str(SRC.parent/"v3_p32x"))
from verifyx import check_files,pinned,audit_leases,sha

BASE=("record","A0","A1","Mean","A2","A3","A4")
PLUS=("F0","A2random","A2strain","A2full")
SEEDS=range(42,47)


def read(k):
    return json.loads((ROOT/k).read_text(encoding="utf8"))


def table(k):
    with (ROOT/"tables"/(k+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def paths(a):
    return BASE+PLUS if a=="D" else BASE


def precheck():
    lock=pinned("seal.json",ROOT,SRC)
    old=ROOT.parent/"amd_v03_p32/freeze.json"
    assert sha(old)==lock["parent"] and len(lock["weights"])==15
    parent=json.loads(old.read_text(encoding="utf8"))
    frozen=read("inputs.json")["files"]
    assert len(frozen)==72
    assert all(k.startswith(("fit_","dev_","cache_fit_","cache_dev_")) and parent["train_data"][k]==h for k,h in frozen.items())
    fail=read("bench/queue.json")
    assert fail["jobs"][0]["error"]=="AttributeError" and sum(fail["codes"].values())>0
    for phase,n in (("bench-r1",1),("fit",15),("integrity",1),("new",5),("score",10)):
        q=read(phase+"/queue.json")
        assert len(q["jobs"])==n and not any(q["codes"].values()) and all(t["status"]=="done" for t in q["jobs"])
    assert read("fit/queue.json")["finished"]<read("integrity/queue.json")["registered"]
    assert read("integrity/queue.json")["finished"]<lock["at"]<read("new/queue.json")["registered"]
    data=read("spatial.json")
    assert read("new/queue.json")["finished"]<data["at"]<read("score/queue.json")["registered"]
    assert data["parent"]==sha(ROOT/"seal.json") and data["modes"]==[[64]*4,[16]*4]
    files={}
    for i in range(5):
        r=read(f"new/source_{i}.json")["result"]
        assert r["first"]==(1490000+i*64 if i<4 else 1491000)
        files.update({z["file"]:z["sha"] for z in r["files"]})
    assert files==data["files"] and len(files)==20
    pilot=read("bench-r1/benchZ_42.json")["result"]
    assert pilot["status"]=="PASS" and pilot["target_change"]==0 and pilot["input_change"]>0
    for t in pilot["checks"]:
        for info in t["heads"].values():
            assert info["empty_exact"] and info["excluded_exact"] and info["backward"] and info["live_effect"]>0
    aud=read("integrity/verifyZ_42.json")["result"]
    assert aud["status"]=="PASS" and all(aud["blocked"].values())
    assert all(all(v["parity"].values()) for v in aud["parent_check"].values())
    for k,r in aud["checks"].items():
        assert aud["flat"][k]==(all(r["match"].values()) and r["speedup"]>1.02)
    run=table("training")
    assert len(run)==45
    for c in "DRF":
        for seed in SEEDS:
            entry=read(f"fit/train{c}_{seed}.json")["result"]
            assert entry["code"]==c and entry["seed"]==seed
            assert entry["weights"]==lock["weights"][f"{c}_{seed}.pt"]
            a=entry["arm"]
            assert a==("D" if c=="F" else c)
            assert entry["cache"]["prior"]==parent["weights"][f"{a}_{seed}.pt"]
            assert {r["kind"] for r in entry["stages"]}==({"F0"} if c=="F" else set(BASE[3:]))
            budget=min(x["train_s"] for x in entry["stages"])
            for z in entry["stages"]:
                name=z["kind"]
                assert z["epochs"]==(16 if c=="F" else 8)
                assert z["batch"]==32 and z["windows"]==z["epochs"]*4096 and z["windows"]==z["updates"]*32
                assert c=="F" or abs(z["params"]/6162-1)<.05
                assert z["graph"]==(pilot["profile"][name]["selected"]=="graph")
                assert z["chosen"]==min(z["curve"],key=lambda y:y["dev"])["epoch"]
                cap=min(y["dev"] for y in z["curve"] if y["train_s"]<=budget+1.e-8)
                item=next(y for y in run if y["arm"]==a and y["path"]==name and int(y["seed"])==seed)
                np.testing.assert_allclose([float(item["dev"]),float(item["cap_dev"])],[z["best"],cap])
    return lock,aud,parent


def workloads(lock,aud,parent):
    total=0
    for a in "DR":
        for seed in SEEDS:
            item=read(f"score/roll{a}_{seed}.json")["result"]
            assert item["original"]==parent["weights"][f"{a}_{seed}.pt"]
            assert item["weights"]==lock["weights"][f"{a}_{seed}.pt"]
            assert item["panel"]==sha(ROOT/"spatial.json") and item["flat"]==aud["flat"]
            assert item["policy"]==read(f"../amd_v03_p32/tune/tune{a}_{seed}.json")["result"]["settings"]
            assert item["work_units"]==len(paths(a))*320
            assert [q["offset"] for q in item["groups"]]==[0,64,128,192,256]
            for q in item["groups"]:
                assert set(q["branches"])==set(paths(a))
                for k,p in q["branches"].items():
                    assert p["n"]==64 and p["steps"]==180 and p["violations"]==0
                    assert p["seconds"]>0 and max(p["residual"])<=32*np.finfo(np.float32).eps
                    if k in ("record","A0","F0"):
                        assert p["reads"]==0
                    elif k=="A2full":
                        assert p["reads"]==p["eligible"]
                    else:
                        assert 0<p["reads"]<=3026*180*64
                    total+=p["n"]
    usage=audit_leases(ROOT)
    summary=read("tables/summary.json")
    assert usage["scored_rollouts"]==summary["trajectories"]==total==28800
    assert usage["scored_substeps"]==summary["substeps"]==total*180
    assert summary["violations"]==0 and usage["nonzero"]==1
    return usage,summary


def statistics():
    family=table("family_pos")
    means=table("metrics")
    pairs=table("paired")
    speed=table("performance")
    logs=table("timing")
    decisions=table("decision")
    assert len(family)==256*2*4 and len(logs)==25*18
    idx=np.random.default_rng(2026123133).integers(0,256,(10000,256))
    main={(z["left"],z["right"]):z for z in table("primary")}
    assert set(main)=={("A2","A1"),("A4","A3")}
    for arm in "DR":
        for h in ("before","after8","after16","end"):
            def keep(z):
                return z["arm"]==arm and z["h"]==h
            g=list(filter(keep,family))
            assert [int(z["family"]) for z in g]==list(range(256))
            valid=np.array([int(z["valid"]) for z in g],bool)
            den=valid[idx].sum(1)
            for name in paths(arm):
                expected=next(q for q in means if keep(q) and q["group"]=="test" and q["path"]==name)
                obs=np.array([float(r[name]) for r in g])[valid]
                np.testing.assert_allclose([np.mean(obs),np.quantile(obs,.95)],[float(expected[k]) for k in ("pos","p95")])
            for q in filter(keep,pairs):
                if q["metric"]!="pos":
                    continue
                z=np.array([float(r[q["left"]])-float(r[q["right"]]) for r in g])
                boot=np.where(valid,z,0.)[idx].sum(1)/den
                stats=[z[valid].mean(),*np.quantile(boot,[.025,.975,.0125,.9875])]
                np.testing.assert_allclose(stats,[float(q[p]) for p in ("delta","lo","hi","lo975","hi975")],atol=1.e-12)
                if int(q["primary"]):
                    assert arm=="D" and h=="end"
                    row=main[q["left"],q["right"]]
                    assert row["better"]==str(bool(stats[-1]<0))
        for k in paths(arm):
            records=[q for q in logs if q["arm"]==arm and q["path"]==k]
            assert len(records)==25
            rec=next(z for z in speed if z["arm"]==arm and z["path"]==k)
            np.testing.assert_allclose(float(rec["median"]),np.median([float(t["seconds"]) for t in records]))
            np.testing.assert_allclose(float(rec["peak"]),max(float(t["peak_mib"]) for t in records))
            if k in ("record","A0"):
                continue
            status=next(q for q in decisions if q["arm"]==arm and q["path"]==k)
            def metric(h,field):
                return next(z for z in pairs if z["arm"]==arm and z["h"]==h and z["left"]==k and
                            z["right"]=="A0" and z["metric"]==field)
            f=lambda h,field,attr:float(metric(h,field)[attr])
            low=next(q for q in means if q["arm"]==arm and q["path"]==k and q["group"]=="low")
            a=float(low["fp"])==0 and f("end","pos","hi")<0 and f("after16","pos","relative")<=.02
            a=a and f("end","vel","relative")<=.02 and f("end","f1","delta")>=-.01
            cost=float(rec["time_ratio"])<=1.5 and float(rec["peak_ratio"])<=2
            assert status["quality"]==str(a) and status["replace"]==str(a and cost)
    return [r for r in decisions if r["replace"]=="True"]


def main(hashes=True):
    if not __debug__:
        raise RuntimeError("Run without -O")
    n=check_files(ROOT,SRC) if hashes else 0
    usage,summary=workloads(*precheck())
    promoted=statistics()
    assert sorted(summary["promotable"])==sorted([q["arm"],q["path"]] for q in promoted)
    print("PASS",n,"files, 45 fits, 28800 scored trajectories, 2 corrected primary comparisons,",
          round(usage["gpu_hours"],5),"GPU h, replacements:",summary["promotable"])


if __name__=="__main__":
    main()
