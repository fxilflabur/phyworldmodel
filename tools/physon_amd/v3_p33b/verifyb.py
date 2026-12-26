"""Independent offline audit of forks, policy choices, pairing, compute and decision rules."""
from pathlib import Path
import json
import csv
import sys
import numpy as np
import replications
import sensitivity
import hashlib

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
ROOT=TOP/"results/amd_v03_p33b"
sys.path.insert(0,str(SRC.parent/"v3_p32x"))
from verifyx import check_files,pinned,audit_leases,sha

QUOTAS={"risk64":64,"risk256":256,"risk756":756,"risk3026":3026,
        "gain256":256,"reverse256":256,"random256":256,"strain256":256}
PATHS={"A0","record","F0","Acal","Fcal",*QUOTAS}
CUTS=[.25,.4,.55,.7,.85,.93,.97,.99,.995,.999]


def read(p):
    return json.loads((ROOT/p).read_text(encoding="utf8"))


def csv_data(p):
    with (ROOT/"tables"/(p+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def calibration(t):
    assert t["source"]=="cal" and t["n"]==64
    base=next(v for v in t["grid"]["Acal"] if v["cut"]==t["original"]["threshold"])
    for k in ("Acal","Fcal"):
        rows=t["grid"][k]
        assert [r["cut"] for r in rows]==CUTS
        def cost(r):
            return sum(max(0.,g) for g in [r["p16"]/base["p16"]-1.02,r["vel"]/base["vel"]-1.02,
                                                base["f1"]-.01-r["f1"]])
        for r in rows:
            assert r["feasible"]==(cost(r)==0.)
            np.testing.assert_allclose(r["violation"],cost(r),atol=1.e-12)
        winner=min(rows,key=lambda r:(cost(r),r["pos"],r["cut"]))
        assert t["selected"][k]==dict(scale=2.,threshold=winner["cut"],feasible=winner["feasible"])


def preparation():
    lock=pinned("seal.json",ROOT,SRC)
    assert lock["parent"]==sha(ROOT.parent/"amd_v03_p33a/seal.json")
    assert lock["starts"]==[1590000,1591000] and lock["n"]==512 and lock["low"]==64
    assert set(lock["paths"])==PATHS and lock["budgets"]==QUOTAS
    assert lock["rng"]==2026123334 and lock["bootstrap"]==10000
    pilot=read("base/baseB_42.json")["result"]
    assert pilot["status"]=="PASS" and pilot["fork_end_equal"] and pilot["count"]==70400
    assert all(q["same"] for q in pilot["references"].values())
    for s in range(42,47):
        train=read(f"design/learn_{s}.json")["result"]
        assert train["weights"]==lock["weights"][f"u_{s}.pt"]
        assert train["train_n"]==563200 and train["dev_n"]==70400 and train["parameters"]==4353
        assert train["epochs"]==len(train["curve"])==24 and train["features"]==34
        assert min(train["curve"],key=lambda v:v["dev"])["epoch"]==train["choice"]
        assert [p["split"] for p in train["branches"]]==["fit"]*8+["dev"]
        assert all(p["n"]==70400 and max(p["residual"])<=32*np.finfo(np.float32).eps for p in train["branches"])
        name=f"caps_{s}.json"
        assert sha(ROOT/"design"/name)==lock["policies"][name]
        calibration(read("design/"+name)["result"])
    check=read("verify/verifyB_42.json")["result"]
    assert check["status"]=="PASS" and check["future_blocked"]
    assert all(check["changes"][k]>0 for k in ("risk256","reverse256"))
    assert read("design/queue.json")["finished"]<read("verify/queue.json")["registered"]
    assert read("verify/queue.json")["finished"]<lock["at"]<read("new/queue.json")["registered"]
    p=read("holdout.json")
    assert read("new/queue.json")["finished"]<p["at"]<read("score/queue.json")["registered"]
    assert p["parent"]==sha(ROOT/"seal.json") and p["modes"]==[[128]*4,[16]*4]
    files={}
    for i in range(9):
        stage=read(f"new/newB_{i}.json")["result"]
        assert stage["first"]==(1590000+64*i if i<8 else 1591000)
        files.update({z["file"]:z["sha"] for z in stage["files"]})
    assert files==p["files"] and len(files)==36
    return lock


def workloads(lock):
    n=0
    for key,expected in (("base",1),("design",10),("verify",1),("new",9),("score",15)):
        q=read(key+"/queue.json")
        assert not any(q["codes"].values()) and len(q["jobs"])==expected and all(j["status"]=="done" for j in q["jobs"])
    observed=set()
    perf={}
    for job in range(15):
        item=read(f"score/finalB_{job}.json")["result"]
        seed=42+job%5
        start=job//5*192
        assert item["seed"]==seed and item["offset"]==start
        assert item["router"]==lock["weights"][f"u_{seed}.pt"]
        assert item["panel"]==sha(ROOT/"holdout.json") and item["n"]==192
        choices=read(f"design/caps_{seed}.json")["result"]
        for name,p in item["policies"].items():
            cfg=choices["selected"].get(name,choices["original"])
            assert p=={k:cfg[k] for k in ("threshold","scale")}
        assert [g["offset"] for g in item["groups"]]==[start,start+64,start+128]
        for k,v in item["reuse"].items():
            assert {"Fcal":"F0","Acal":"A0"}[k]==v and item["policies"][k]==item["policies"][v]
        for group in item["groups"]:
            used=group["paths"]
            batch=group["offset"]
            assert set(used)==PATHS-set(item["reuse"])
            assert (seed,batch) not in observed
            observed.add((seed,batch))
            for key,x in used.items():
                assert x["n"]==64 and x["violations"]==0 and max(x["residual"])<=32*np.finfo(np.float32).eps
                cap=QUOTAS.get(key,0)
                assert 0<=x["reads"]<=min(x["eligible"],64*180*cap) and x["quota"]==cap
                assert x["routes"]==(11 if key in ("gain256","reverse256") else 0)
                n+=64
            for k in PATHS:
                source=item["reuse"].get(k,k)
                perf.setdefault(k,[]).append(used[source])
    assert len(observed)==45
    usage=audit_leases(ROOT)
    summary=read("tables/summary.json")
    assert n==usage["scored_rollouts"]==summary["trajectories"]
    assert n*180==usage["scored_substeps"]==summary["substeps"] and summary["violations"]==0
    assert summary["equivalent"]==13*576*5 and usage["nonzero"]==0
    timers=csv_data("performance")
    for row in timers:
        group=perf[row["path"]]
        assert len(group)==45
        np.testing.assert_allclose(float(row["median"]),np.median([t["seconds"] for t in group]))
        np.testing.assert_allclose(float(row["peak"]),max(t["peak_mib"] for t in group))
        np.testing.assert_allclose(float(row["mean_reads"]),sum(t["reads"] for t in group)/(45*64*180))
    return usage,summary


def decisions(summary):
    gates=csv_data("decision")
    pairs=csv_data("paired")
    metrics=csv_data("metrics")
    perf=csv_data("performance")
    family=csv_data("family_pos")
    idx=np.random.default_rng(2026123334).integers(0,512,(10000,512))
    assert len(family)==2048 and len(gates)==11
    assert sum(r["primary"]=="True" for r in pairs)==2
    for index,h in enumerate(("before","after8","after16","end")):
        group=[v for v in family if v["h"]==h]
        assert [int(t["family"]) for t in group]==list(range(512))
        mask=np.array([int(t["valid"]) for t in group],bool)
        den=mask[idx].sum(1)
        assert int(mask.sum())==summary["valid"][index]
        series={k:np.array([float(z[k]) for z in group]) for k in PATHS}
        for k,v in series.items():
            m=next(t for t in metrics if t["path"]==k and t["group"]=="test" and t["h"]==h)
            np.testing.assert_allclose([v[mask].mean(),np.quantile(v[mask],.95)],[float(m["pos"]),float(m["p95"])])
        for r in [v for v in pairs if v["h"]==h and v["metric"]=="pos"]:
            diff=series[r["left"]]-series[r["right"]]
            z=np.where(mask,diff,0.)[idx].sum(1)/den
            expected=[diff[mask].mean(),*np.quantile(z,[.025,.975,.0125,.9875])]
            np.testing.assert_allclose(expected,[float(r[k]) for k in ("delta","lo","hi","lo975","hi975")],atol=1.e-12)
    replacements=[]
    for row in gates:
        name=row["path"]
        def val(h="end",k="pos",field="relative",base="A0"):
            return float(next(z[field] for z in pairs if z["h"]==h and z["metric"]==k and z["left"]==name and z["right"]==base))
        lo=next(v for v in metrics if v["path"]==name and v["group"]=="low")
        speed=next(v for v in perf if v["path"]==name)
        quality=(val(field="hi")<0 and val("after16")<=.02 and val(k="vel")<=.02 and
                 val(k="f1",field="delta")>=-.01 and float(lo["fp"])==0)
        cost=float(speed["time_ratio"])<=1.5 and float(speed["memory_ratio"])<=2.
        primary=((name=="risk256" and val(field="hi975")<0) or
                 (name=="gain256" and val(field="hi975",base="risk256")<0))
        assert (row["quality"],row["cost"],row["primary"])==(str(quality),str(cost),str(primary))
        assert row["replace"]==str(quality and cost and primary)
        if quality and cost and primary:
            replacements.append(name)
    assert sorted(replacements)==sorted(summary["replacements"])


def inventory():
    report=read("cloud-files.json")
    assert report["program"]==sha(SRC/"cloudcheck.py")
    specs={
        "p32":("freeze","panel",("score","diag")),
        "p32x":("xplan","panelx",("interventions",)),
        "p32y":("frozen","confirm",("confirm-run",)),
        "p33a":("seal","spatial",("score",)),
        "p33b":("seal","holdout",("score",))
    }
    n=0
    for key,(freeze,inputs,phases) in specs.items():
        info=report["stages"][key]
        path=ROOT.parent/("amd_v03_"+key)
        book=path/(freeze+".json")
        sources=path/(inputs+".json")
        assert info["lock"]==sha(book) and info["panel"]==sha(sources)
        lock=json.loads(book.read_text(encoding="utf8"))
        store={"models/"+k:h for k,h in lock.get("weights",{}).items()}
        store.update({("work/" if k.startswith("cache_") else "data/")+k:h for k,h in lock.get("train_data",{}).items()})
        for k,h in json.loads(sources.read_text(encoding="utf8"))["files"].items():
            store[("oracle/" if k.startswith(("material_","target_")) else "data/")+k]=h
        for phase in phases:
            for q in json.loads((path/phase/"queue.json").read_text(encoding="utf8"))["jobs"]:
                name=q["name"]
                r=json.loads((path/phase/(name+".json")).read_text(encoding="utf8"))["result"]
                store["stats/"+name.replace("investigate","diagnose")+".npz"]=r["stats_sha"]
        assert info["inventory_hash"]==hashlib.sha256(json.dumps(store,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        assert len(store)==info["files"]
        n+=len(store)
    assert n==report["files"]==368


def main(hashes=True):
    if not __debug__:
        raise RuntimeError("Run without -O")
    n=check_files(ROOT,SRC) if hashes else 0
    lock=preparation()
    usage,summary=workloads(lock)
    decisions(summary)
    replications.main(True)
    sensitivity.main(True)
    inventory()
    print("PASS",n,"files, 5 regional predictors,",summary["trajectories"],"trajectories,",
          round(usage["gpu_hours"],5),"GPU h, replacements:",summary["replacements"])


if __name__=="__main__":
    main()
