"""Offline validation of locked timing records and all reported equality fields. NumPy only."""
from pathlib import Path
from statistics import median
import itertools
import sys
import numpy as np

SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC.parent/"v4_ft"))
from verify4 import audit_leases,check_files,pinned,sha,table,read,check_queue,result
ROOT=SRC.parents[2]
A=ROOT/"results/amd_v04_fast"
M=A.parent/"amd_v04_memory"
W=A.parent/"amd_v04_window"
ORDERS=list(itertools.permutations(("old","standard","fast")))


def close(a,b):
    np.testing.assert_allclose(float(a),float(b),rtol=1.e-12,atol=1.e-13)


def match(z):
    assert z["all"] and set(z["fields"])=={"x","v","first","cum","residual","violations"}
    assert all(z["fields"].values()) and not any(z[k] for k in ("max_x","max_v","changed_first","changed_live"))


def first():
    lock=read(A/"fast.json")
    assert lock["parent"]==sha(W/"frozen.json") and lock["dev"]==sha(A/"traj/probeRoll_101.json")
    for k,h in lock["scripts"].items():
        f=ROOT/"docs"/Path(k).name if k.startswith("protocol/") else SRC/Path(k).name
        if f.name=="launch.py":
            f=SRC.parent/"v3_p2/launch.py"
        assert sha(f)==h,k
    assert lock["start"]==2200000 and lock["generator"]==2026124101 and lock["arms"]==list(map(list,ORDERS))
    for phase in ("profile","ops","traj"):
        assert check_queue(A,phase,1)["finished"]<lock["at"]
    z=result(A,"profile","traceFT_101")
    assert z["parity"] and z["triton"]=="3.8.0"
    ops=result(A,"ops","probeOps_101")
    assert ops["unique"]==64 and ops["source"]=="dev"
    for k,rec in ops["results"].items():
        times=rec["variants"]
        for entry in times.values():
            assert len(entry["samples"])==16
            close(median(entry["samples"]),entry["median_ms"])
            assert entry["exact"]==(entry["max_delta"]==0 and entry["changed"]==0)
        ok={name:t["median_ms"] for name,t in times.items() if t["exact"] and t["median_ms"]<times["eager"]["median_ms"]*.98}
        assert min(ok,key=ok.get)==rec["selected"]==lock["config"][k]
    trip=result(A,"traj","probeRoll_101")
    assert trip["approved"] and trip["faster"] and trip["selected"]==lock["config"]
    for s in trip["results"].values():
        for v in s.values():
            match(v["exact"])
        assert s["combined"]["perf"]["seconds"]<s["standard"]["perf"]["seconds"]
    return lock


def second(prior):
    lock=pinned("lock.json",M,SRC.parent/"v4_memory")
    assert lock["prior"]==sha(A/"fast.json") and lock["config"]==prior["config"]
    assert lock["start"]==2210000 and lock["seed"]==2026124102
    assert check_queue(M,"dev",1)["finished"]<lock["at"]
    dev=result(M,"dev","devMem_101")
    eligible={}
    for opt in ("unchanged","prefix","decoder32","decoder16"):
        t=[]
        for row in dev["matches"].values():
            match(row[opt]["equality"])
            a,b=row[opt]["stats"],row["old"]["stats"]
            if a["seconds"]<=2*b["seconds"] and a["peak"]<=2*b["peak"]:
                t.append(a["seconds"]/b["seconds"])
        if len(t)==2:
            eligible[opt]=sum(t)
    assert min(eligible,key=eligible.get)==dev["choice"]==lock["option"]=="decoder16"
    failed=read(M/"benchmark/queue.json")
    assert all(x["status"] in ("pending","failed") for x in failed["jobs"])
    assert sum(x.get("error")=="FileNotFoundError" for x in failed["jobs"])==8
    assert sha(M/"samples/independent_0.json")==sha(M/"samples/prepareMem_0.json")
    assert failed["sources"]==read(M/"benchmark-r1/queue.json")["sources"]
    return lock


def audit(root,lock):
    mem=root==M
    phase,arm=("benchmark-r1","mem") if mem else ("benchmark","independent")
    assert lock["n"]==128 and lock["seeds"]==list(range(101,117))
    warm=check_queue(root,"samples",1)
    jobs=check_queue(root,phase,16)
    assert lock["at"]<warm["registered"]<warm["finished"]<jobs["registered"]
    generated=result(root,"samples",warm["jobs"][0]["name"])
    assert generated["counts"]==[32]*4 and len(generated["files"])==8
    assert generated["first"]==lock["start"] and generated["config"]==lock.get("generator",lock.get("seed"))
    counts=0
    steps=0
    checks={}
    measurements={}
    for seed in lock["seeds"]:
        res=result(root,phase,f"{arm}_{seed}")
        assert res["seed"]==seed and res["identical"] and res["warm_s"]>0
        controls=result(W,"refit-eval",f"devSTE_{seed}")["controls"]
        assert len(res["groups"])==(4 if mem else 6)
        for x in res["groups"]:
            n,o,start=x["size"],x["origin"],x["offset"]
            assert n in (1,64) and o in (19,32) and start in (0,64)
            assert n==64 or (not mem and start==0)
            assert x["limit"]==controls[str(o*4)]["limit"]
            key=(seed,start,n,o)
            assert key not in checks and x["seed"]==seed
            expected=ORDERS[(seed-101+(start//64)*3+int(o==32))%6]
            assert tuple(x["order"])==expected
            match(x["equality"])
            checks[key]=True
            for i,k in enumerate(expected):
                v=x["perf"][k]
                assert v["finite"] and v["violations"]==0 and max(v["residual"])<=32*np.finfo(np.float32).eps
                assert v["n"]==n and v["steps"]==256-4*o and min(v["seconds"],v["gpu_ms"],v["peak"])>0
                measurements[key+(k,)]=(i,v)
                counts+=n
                steps+=v["steps"]*n
    obs=table(root,"samples")
    pairs=table(root,"identical")
    assert len(checks)==len(pairs)==(64 if mem else 96) and len(measurements)==len(obs)
    def key(d):
        return tuple(int(d[k]) for k in ("seed","offset","size","origin"))
    assert {key(d) for d in pairs}==set(checks)
    for d in pairs:
        assert d["exact"]=="True" and not any(float(d[k]) for k in ("changed","mask","dx","dv"))
    assert {key(d)+(d["variant"],) for d in obs}==set(measurements)
    for d in obs:
        j,v=measurements[key(d)+(d["variant"],)]
        assert int(d["order"])==j and int(d["steps"])==v["steps"]
        for col,name in (("seconds","seconds"),("cuda_ms","gpu_ms"),("peak","peak"),("transfer","transfer_s")):
            close(d[col],v[name])
    ratios=[]
    for row in table(root,"performance"):
        b,o,k=int(row["size"]),int(row["origin"]),row["variant"]
        group={tag:[v for (_,_,size,origin,variant),(_,v) in measurements.items()
                    if (size,origin,variant)==(b,o,tag)] for tag in ("standard","old","fast")}
        times=[v["seconds"] for v in group[k]]
        m={t:median(v["seconds"] for v in items) for t,items in group.items()}
        high={t:max(v["peak"] for v in items) for t,items in group.items()}
        assert len(times)==int(row["measurements"])==(32 if b==64 else 16)
        for name,val in dict(median=m[k],p95=np.quantile(times,.95),peak=high[k],throughput=len(times)*b/sum(times),
                             vs_old=m[k]/m["old"],memory_ratio=high[k]/high["old"],vs_standard=m[k]/m["standard"]).items():
            close(row[name],val)
        if k=="fast":
            assert m[k]<m["standard"]
            if b==64:
                ratios.append((m[k]/m["old"],high[k]/high["old"]))
    assert len(ratios)==2
    summary=read(root/"tables/summary.json")
    account=audit_leases(root)
    assert summary["lock"]==sha(root/("lock.json" if mem else "fast.json"))
    assert summary["comparisons"]==summary["identical"]==len(checks) and summary["approved"]
    assert counts==summary["trajectories"]==account["scored_rollouts"]
    assert steps==summary["substeps"]==account["scored_substeps"]
    assert summary["cost64"]==all(max(a)<=2 for a in ratios)==mem
    print("PASS",summary["stage"],len(checks),"matched groups of trajectories,",counts,"runs, B64 cost",summary["cost64"])


def main(hashes=True):
    assert __debug__
    if hashes:
        for r,src in ((A,SRC),(M,SRC.parent/"v4_memory")):
            print(check_files(r,src),"files checked",r.name)
    prior=first()
    audit(A,prior)
    audit(M,second(prior))


if __name__=="__main__":
    main()
