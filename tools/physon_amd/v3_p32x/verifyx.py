"""Independent offline integrity, policy, and paired diagnostic verifier. NumPy only."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
ROOT=TOP/"results/amd_v03_p32x"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(f):
    return json.loads((ROOT/f).read_text(encoding="utf8"))


def table(name):
    with (ROOT/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def check_files(root,src):
    manifest=root/"SHA256SUMS"
    done=set()
    for line in manifest.read_text(encoding="utf8").splitlines():
        h,file=line.split("  ",1)
        p=(TOP/file).resolve()
        assert p.is_relative_to(TOP) and p not in done
        assert h==sha(p),file
        done.add(p)
    paths={p.resolve() for p in root.rglob("*") if p.is_file() and p!=manifest}
    paths.update(p.resolve() for p in src.glob("*.py"))
    assert paths<=done,paths-done
    return len(done)


def pinned(f,root,src):
    q=json.loads((root/f).read_text(encoding="utf8"))
    for file,h in q["programs"].items():
        name=Path(file).name
        if name=="launch.py":
            p=TOP/"tools/physon_amd/v3_p2/launch.py"
        elif name=="attention.json":
            p=TOP/"results/amd_v03_p31/attention.json"
        elif file.startswith("protocol/"):
            p=TOP/"docs"/name
        else:
            p=src/name
        assert h==sha(p),file
    return q


def audit_leases(root):
    a=json.loads((root/"account/usage.json").read_text(encoding="utf8"))
    assert a["no_overlap"] and a["astra_calls"]==0
    intervals=[]
    seconds=0
    nbad=0
    for file in root.glob("*/queue.json"):
        q=json.loads(file.read_text(encoding="utf8"))
        assert q["phase"]==file.parent.name and q["astra_calls"]==0
        assert len(q["leases"])==q["workers"]*2
        for name,code in q["codes"].items():
            nbad+=int(code!=0)
            records={d["kind"]:d for d in q["leases"] if d["worker"]==name}
            start,end=records["lock"],records["release"]
            assert start["gpu"]==end["gpu"] and start["at"]<end["at"]
            assert end["code"]==code
            for key in ("before","after"):
                p=start[key]
                assert p["uuid"]==start["uuid"] and not p["reserved"] and not p["process"]
                assert p["memory"]<512 and p["load"]<=10
            seconds+=end["seconds"]
            intervals.append((start["gpu"],start["at"],end["at"]))
        for job in q["jobs"]:
            if job["status"]=="done":
                p=file.parent/(job["name"]+".json")
                v=json.loads(p.read_text(encoding="utf8"))
                assert v["slot"]==job["slot"] and v["worker"]==job["worker"]
    for i,(gpu,lo,hi) in enumerate(intervals):
        for card,u,v in intervals[:i]:
            assert card!=gpu or lo>=v or hi<=u
    assert len(intervals)==a["leases"] and nbad==a["nonzero"]
    np.testing.assert_allclose(seconds/3600,a["gpu_hours"])
    return a


def inspect_inputs():
    lock=pinned("xplan.json",ROOT,SRC)
    assert lock["parent"]==sha(TOP/"results/amd_v03_p32/freeze.json")
    assert lock["panel"]==sha(ROOT/"panelx.json")
    source=read("panelx.json")
    assert source["first"]==1290000 and source["n"]==256 and source["modes"]==[64]*4
    assert len(source["files"])==32
    files={}
    for i in range(4):
        rec=read(("data-base" if i==0 else "data-rest")+f"/new_{i}.json")["result"]
        assert rec["first"]==1290000+i*64 and rec["config"]==2026122801
        files.update({q["name"]:q["sha"] for q in rec["files"]})
    assert files==source["files"]
    baseline=read("single/baseline_42.json")["result"]
    assert baseline["exact_replay"] and baseline["exact_mirror"] and baseline["blocked_future"]
    assert read("decisions/queue.json")["finished"]<lock["at"]<read("interventions/queue.json")["registered"]
    for name,h in lock["policies"].items():
        f=ROOT/"decisions"/name
        assert sha(f)==h
        a=read("decisions/"+name)["result"]
        assert a["data"]=="cal" and a["n"]==64 and not a["truth_inputs"]
        for rec in ["no_release","record","write","decision"]:
            z=a[rec]
            assert z["chosen"]==z["scales"][int(np.argmin(z["nll"]))]
        options=[]
        for item in a["grid"]:
            q=np.array(item["metrics"])/np.array(a["record_pos"])
            score=.2*q[3]+.3*q[4]+.5*q[5]
            np.testing.assert_allclose(item["cost"],score,atol=1.e-10)
            if q[0]<=1.02:
                options.append((score,item["cut"]))
        assert a["policy"]["threshold"]==(min(options)[1] if options else a["original"]["threshold"])
        assert a["policy"]["scale"]==2 and a["score_scale"]==a["decision"]["chosen"]
    assert len(lock["policies"])==15
    return lock


def pairs():
    rows=table("tables/family_pos")
    report=table("tables/paired")
    parts=table("tables/shapley")
    means=table("tables/metrics")
    assert len(rows)==256*4*3
    rng=np.random.default_rng(2026122832)
    idx=rng.integers(0,256,(10000,256))
    for arm in "RDT":
        for h in ("before","after8","after16","end"):
            def match(row):
                return row["arm"]==arm and row["h"]==h
            r=list(filter(match,rows))
            assert [int(x["family"]) for x in r]==list(range(256))
            valid=np.array([int(x["valid"]) for x in r],bool)
            def data(k):
                return np.array([float(row[k]) for row in r])
            def check(x,row):
                d=np.where(valid,x,0.)
                avg=d.sum()/valid.sum()
                boot=d[idx].sum(1)/valid[idx].sum(1)
                low,high=np.quantile(boot,[.025,.975])
                np.testing.assert_allclose([avg,low,high],[float(row[k]) for k in ("mean","lo","hi")],atol=1.e-12)
                assert int(row["n"])==int(valid.sum())
            for row in filter(match,means):
                if row["path"] in r[0]:
                    np.testing.assert_allclose(data(row["path"])[valid].mean(),float(row["pos"]),atol=1.e-12)
            for row in filter(match,report):
                if row["metric"]=="pos":
                    check(data(row["left"])-data(row["right"]),row)
            v=[data("write")]+[data(f"switch{i}") for i in range(1,8)]
            # Explicit Shapley subset weights, independent of the six-orders implementation.
            for row in filter(match,parts):
                i=1<<"FNT".index(row["factor"])
                other=[x for x in range(8) if x&i==0]
                x=sum((v[t]-v[t+i])*(1/6 if t.bit_count()==1 else 1/3) for t in other)
                check(x,row)


def main(hashes=True):
    if not __debug__:
        raise RuntimeError("Run without -O")
    n=check_files(ROOT,SRC) if hashes else 0
    lock=inspect_inputs()
    q=read("interventions/queue.json")
    assert not any(q["codes"].values()) and len(q["jobs"])==15
    assert {j["name"] for j in q["jobs"]}=={f"investigate{a}_{s}" for a in "RDT" for s in range(42,47)}
    assert all(j["status"]=="done" for j in q["jobs"])
    count=0
    for j in q["jobs"]:
        v=read("interventions/"+j["name"]+".json")["result"]
        assert v["panel"]==lock["panel"] and len(v["groups"])==4
        assert v["weights"]==read("../amd_v03_p32/freeze.json")["weights"][v["arm"]+"_"+str(v["seed"])+".pt"]
        for g in v["groups"]:
            assert g["replay_exact"] and g["n"]==64
            expected={"write","record","damage","median","known_k","known_c",*[f"switch{i}" for i in range(8)]}
            if v["decision"]!=v["primary"]:
                expected.add("decision")
            if v["arm"]=="D" and v["seed"]==42:
                expected.update(("known_both","known_full"))
            assert set(g["branches"])==expected
            for z in g["branches"].values():
                count+=z["n"]
                assert z["violations"]==0 and max(z["residual"])<=32*np.finfo(np.float32).eps
    usage=audit_leases(ROOT)
    s=read("tables/summary.json")
    assert s["trajectories"]==count==usage["scored_rollouts"] and s["substeps"]==count*180
    assert s["exact_replay"]==3840 and s["violations"]==0
    pairs()
    print("PASS",n,"files",count,"diagnostic trajectories, 3840 exact replays, 15 sealed decisions,",
          round(usage["gpu_hours"],5),"GPU h")


if __name__=="__main__":
    main()
