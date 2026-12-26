"""NumPy-only offline verification for the P3.2Y ordinary predictions and isolated twins."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
ROOT=TOP/"results/amd_v03_p32y"
sys.path.insert(0,str(SRC.parent/"v3_p32x"))
from verifyx import pinned,sha,audit_leases,check_files


def read(k):
    return json.loads((ROOT/k).read_text(encoding="utf8"))


def table(k):
    with (ROOT/"tables"/(k+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def sources():
    a=pinned("frozen.json",ROOT,SRC)
    assert a["xplan"]==sha(ROOT.parent/"amd_v03_p32x/xplan.json")
    assert a["rng"]==2026122932 and a["bootstrap"]==10000 and a["starts"]==[1390000,1391000]
    confirm=read("confirm.json")
    assert confirm["parent"]==sha(ROOT/"frozen.json")
    assert confirm["modes"]==[[64]*4,[16]*4]
    assert read("pilot/queue.json")["finished"]<a["at"]<read("new/queue.json")["registered"]
    assert read("new/queue.json")["finished"]<confirm["at"]<read("confirm-run/queue.json")["registered"]
    pilot=read("pilot/pilot_42.json")["result"]
    assert all(z["match"] and z["blocked"] and z["hidden"] for z in pilot["trace"])
    p=pilot["profile"]
    assert a["chunk"]==pilot["chunk"]==(4 if p[1]["match"] and p[1]["rate"]>1.02*p[0]["rate"] else 1)
    gen={}
    for i in range(5):
        q=read(f"new/simulate_{i}.json")["result"]
        assert q["first"]==(1390000+64*i if i<4 else 1391000) and q["low"]==(i==4)
        gen.update({z["name"]:z["sha"] for z in q["files"]})
    assert gen==confirm["files"] and len(gen)==40
    return a


def twins():
    all_rows=[]
    for j in range(4):
        result=read(("twin-rest" if j else "twin-base")+f"/twins_{j}.json")["result"]
        assert result["exact"] and result["families"]==64 and result["prefix_checks"]==256
        assert result["panel"]==sha(ROOT.parent/"amd_v03_p32x/panelx.json")
        all_rows+=result["rows"]
    assert len(all_rows)==1024
    data=table("twins")
    assert len(data)==4
    for entry in data:
        f=[z for z in all_rows if z["origin"]==int(entry["origin"]) and z["visible"]==int(entry["visible"])]
        assert {q["family"] for q in f}==set(range(256))
        assert int(entry["distinct"])==sum(v["xor"]>0 for v in f)
        if int(entry["visible"]):
            assert not any(q["damage_diff"] for q in f)
        for k in ("x_end","x_window","v_end","v_window"):
            np.testing.assert_allclose(float(entry[k+"_bound_mean"]),np.mean([v[k] for v in f])/2)


def workloads():
    q=read("confirm-run/queue.json")
    expected={f"compare{a}_{s}" for a in "RDT" for s in range(42,47)}|{f"belief_{i}" for i in range(5)}
    assert not any(q["codes"].values()) and {v["name"] for v in q["jobs"]}==expected
    count=steps=0
    for j in q["jobs"]:
        assert j["status"]=="done"
        rec=read("confirm-run/"+j["name"]+".json")["result"]
        assert rec["panel"]==sha(ROOT/"confirm.json")
        if "groups" in rec:
            a,s=rec["arm"],rec["seed"]
            policy=read(f"../amd_v03_p32x/decisions/calibrate{a}_{s}.json")["result"]
            assert rec["new"]==policy["policy"] and rec["scale"]==policy["score_scale"]
            assert rec["original"]==policy["original"] and rec["same"]==(rec["new"]==rec["original"])
            assert rec["weights"]==read("../amd_v03_p32/freeze.json")["weights"][f"{a}_{s}.pt"]
            assert [g["offset"] for g in rec["groups"]]==[0,64,128,192,256]
            branches=[p for g in rec["groups"] for p in g["branches"]]
            assert len(branches)==5*(2 if a=="D" else 1)*(3+(a=="D")-rec["same"])
        else:
            assert rec["prediction_end"]<rec["labels_opened"]
            assert rec["n"]==64 and rec["work_units"]==64*70
            branches=rec["branches"]
            assert len(branches)==6
        assert all(p["violations"]==0 and max(p["residual"])<=32*np.finfo(np.float32).eps for p in branches)
        assert sum(p["n"] for p in branches)==rec["work_units"]
        assert sum(p["n"]*p["steps"] for p in branches)==rec["scored_steps"]
        count+=rec["work_units"]
        steps+=rec["scored_steps"]
    usage=audit_leases(ROOT)
    v=read("tables/summary.json")
    assert v["trajectories"]==usage["scored_rollouts"]==count
    assert v["substeps"]==usage["scored_substeps"]==steps
    assert v["violations"]==0 and v["n"]==256 and v["low"]==64
    return count,usage


def check_numbers():
    pairs=table("paired")
    data=table("family_pos")
    metrics=table("metrics")
    summary=read("tables/summary.json")
    gates=summary["gates"]
    assert len(gates)==6
    idx=np.random.default_rng(2026122932).integers(0,256,(10000,256))
    for a,o in (("R",19),("D",19),("T",19),("D",32)):
        for h in ("before","after8","after16","end"):
            def keep(z):
                return z["arm"]==a and int(z["origin"])==o and z["h"]==h
            rows=list(filter(keep,data))
            assert [int(v["family"]) for v in rows]==list(range(256))
            mask=np.array([int(v["valid"]) for v in rows],bool)
            den=mask[idx].sum(1)
            for row in filter(keep,pairs):
                if row["metric"]!="pos":
                    continue
                d=np.array([float(v[row["left"]])-float(v[row["right"]]) for v in rows])
                vals=np.where(mask,d,0.)[idx].sum(1)/den
                np.testing.assert_allclose([d[mask].mean(),*np.quantile(vals,[.025,.975])],
                                           [float(row[k]) for k in ("mean","lo","hi")],atol=1.e-12)
                assert int(row["n"])==mask.sum()
            for row in metrics:
                if row["group"]!="test" or not (keep(row) or (a=="D" and row["arm"]=="physics" and row["h"]==h and int(row["origin"])==o)):
                    continue
                point=np.array([float(v[row["path"]]) for v in rows])[mask]
                np.testing.assert_allclose(point.mean(),float(row["pos"]),atol=1.e-12)
                np.testing.assert_allclose(np.quantile(point,.95),float(row["p95"]),atol=1.e-12)
    for rec in gates:
        name=rec["path"]
        def here(z):
            return z["arm"]==rec["arm"] and int(z["origin"])==rec["origin"]
        def metric(branch,k,category="test"):
            return float(next(v for v in metrics if here(v) and v["h"]=="end" and v["group"]==category and v["path"]==branch)[k])
        def test(h,k="pos",field="relative"):
            return float(next(v for v in pairs if here(v) and v["h"]==h and v["metric"]==k and v["left"]==name and v["right"]=="write")[field])
        delta=metric(name,"f1")-metric("write","f1")
        passed=(test("end",field="hi")<0 and test("after16")<=.02 and test("end","vel")<=.05
                and metric(name,"fp","low")==0 and (name=="hybrid" or test("after8")<=.05))
        assert rec["motion"]==passed and rec["joint"]==(passed and delta>=(-.02 if name=="policy" else 0.))
    assert len(table("material"))==8
    return gates


def main(hashes=True):
    if not __debug__:
        raise RuntimeError("Run without -O")
    n=check_files(ROOT,SRC) if hashes else 0
    sources()
    twins()
    count,a=workloads()
    gates=check_numbers()
    print("PASS",n,"files, 1024 equal-prefix twin pairs,",count,"physical trajectories,",
          round(a["gpu_hours"],5),"GPU h, gates",[(q["arm"],q["origin"],q["path"],q["joint"]) for q in gates])


if __name__=="__main__":
    main()
