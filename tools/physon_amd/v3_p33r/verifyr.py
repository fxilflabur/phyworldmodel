"""Offline seed-by-scene verification for the full independent replication."""
from pathlib import Path
import hashlib
import json
import csv
import sys
import numpy as np
import loads_r
import archive_r

ROOT=Path(__file__).resolve().parents[3]
SRC=Path(__file__).resolve().parent
R=ROOT/"results/amd_v03_p33r"
sys.path.insert(0,str(SRC.parent/"v3_p32x"))
from verifyx import audit_leases,check_files,sha,pinned
from crossed_r import ARMS,HORIZONS,paired,judge

SEEDS=range(101,117)


def read(k):
    return json.loads((R/k).read_text(encoding="utf8"))


def table(name):
    with (R/"tables"/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def setup():
    lock=pinned("seal.json",R,SRC)
    pin=read("sources.json")
    assert sha(R/"sources.json")==lock["sources"]
    assert lock["seeds"]==pin["seeds"]==list(SEEDS)
    assert lock["starts"]==[1690000,1691000] and lock["draws"]==50000 and lock["rng"]==2026123433
    assert lock["min_seeds"]==12
    assert pin["coarse"]==read("../amd_v03_p2/dataset.json")["files"]["coarse.pt"][1]
    assert pin["recipe"]==sha(R.parent/"amd_v03_p31/recipe.json")
    for path,h in pin["pins"].items():
        assert sha(SRC.parent/path)==h
    parent=read("../amd_v03_p32/freeze.json")["train_data"]
    assert len(pin["files"])==48
    assert all(parent[k]==v and k.startswith(("cache_fit_","cache_dev_","dev_","cal_","release_"))
               for k,v in pin["files"].items())
    assert pin["hashes"]==[sha(R.parent/k) for k in ("amd_v03_p32/freeze.json","amd_v03_p32y/frozen.json","amd_v03_p33b/seal.json")]
    assert len(lock["weights"])==64
    for phase,n in (("baseline",1),("train",15),("check",1),("new",5),("score",16)):
        q=read(f"{phase}/queue.json")
        assert len(q["jobs"])==n and not any(q["codes"].values()) and all(x["status"]=="done" for x in q["jobs"])
    assert read("baseline/queue.json")["finished"]<read("train/queue.json")["registered"]
    assert max(read(k+"/queue.json")["finished"] for k in ("train","check"))<lock["at"]<read("new/queue.json")["registered"]
    proto=read("replica.json")
    assert read("new/queue.json")["finished"]<proto["at"]<read("score/queue.json")["registered"]
    assert proto["parent"]==sha(R/"seal.json") and proto["modes"]==[[64]*4,[16]*4]
    records={}
    for i in range(5):
        v=read(f"new/generateR_{i}.json")["result"]
        assert v["first"]==(1690000+64*i if i<4 else 1691000)
        records.update({f["file"]:f["sha"] for f in v["files"]})
    assert records==proto["files"] and len(records)==20
    b=read("check/checkR_101.json")["result"]
    assert b["source"]=="dev" and b["status"]=="PASS" and all(r["exact"] for r in b["paths"].values())
    return lock


def training(lock):
    total=0
    for seed in SEEDS:
        q=read(("baseline" if seed==101 else "train")+f"/chain_{seed}.json")["result"]
        assert q["status"]=="PASS" and q["seed"]==seed
        a,b,c=q["ap"],q["temporal"],q["heads"]
        for name,h in (("AP",a["weights"]),("D",b["weights"]),("heads",c["weights"])):
            assert h==lock["weights"][f"{name}_{seed}.pt"]
        assert q["settings_sha"]==lock["weights"][f"settings_{seed}.json"]
        assert [u["n"] for u in c["cache"]]==[4096,512]
        series=[a,b,*c["stages"]]
        assert [v["stage"] for v in series]==["AP","D","elastic","event","A3"]
        assert [v["epochs"] for v in series]==[48,48,12,16,8]
        assert [v["batch"] for v in series]==[608,608,32,32,32]
        assert sum(v["windows"] for v in series)==q["work_units"]==2277888
        for stage in series:
            assert stage["updates"]*stage["batch"]==stage["windows"]
            z=stage["scores"] if "scores" in stage else [(t["epoch"],t["dev"]) for t in stage["curve"]]
            winner=min(z,key=lambda t:t[1])
            assert stage["chosen"]==winner[0] and stage["best"]==winner[1]
        p=q["calibration"]
        assert p["matched"]==[76,128] and p["dev_cases"]==64
        assert p["settings"]["scale"]==p["scales"][int(np.argmin(p["nll"]))]
        assert [x["cut"] for x in p["choices"]]==[.25,.4,.55,.7,.85]
        for entry in p["choices"]:
            d=entry["ratio"]
            expected=.45*d[3]+.45*d[4]+.1*d[5]+2*max(0.,d[0]-1.01)
            np.testing.assert_allclose(expected,entry["cost"],atol=1.e-12)
        assert min(p["choices"],key=lambda v:v["cost"])["cut"]==p["settings"]["threshold"]
        s=read(f"score/repeat_{seed}.json")["result"]
        assert s["panel"]==sha(R/"replica.json") and s["heads"]==c["weights"] and s["policy"]==p["settings"]
        assert s["work_units"]==1600 and s["scored_steps"]==320*(180*3+128*2)
        assert [g["offset"] for g in s["groups"]]==[0,64,128,192,256]
        for g in s["groups"]:
            assert set(g["paths"])==set(ARMS)
            for name,receipt in g["paths"].items():
                assert not receipt["violations"] and max(receipt["residual"])<=32*np.finfo(np.float32).eps
                assert receipt["reads"]==(64*256*180 if name=="risk19" else 0)
                assert receipt["steps"]==(180 if name.endswith("19") else 128) and receipt["n"]==64
                total+=receipt["steps"]*64
    for name in ("AP","D","heads"):
        assert len({lock["weights"][f"{name}_{s}.pt"] for s in SEEDS})==16
    usage=audit_leases(R)
    assert usage["scored_rollouts"]==25600 and usage["scored_substeps"]==total==4075520
    return usage


def numbers():
    valid={k:np.zeros((256,4),dtype=bool) for k in (19,32)}
    data={p:np.empty((256,16,4,2),dtype=float) for p in ARMS}
    means=table("metrics")
    seeds=table("seeds")
    for j,h in enumerate(HORIZONS):
        rows=table("errors_"+h)
        assert len(rows)==4096
        for t,r in enumerate(rows):
            n,s=divmod(t,16)
            assert int(r["family"])==n and int(r["seed"])==101+s
            for k in valid:
                flag=bool(int(r[f"valid{k}"]))
                if s==0:
                    valid[k][n,j]=flag
                assert valid[k][n,j]==flag
            for key in ARMS:
                data[key][n,s,j]=[float(r[key+"_"+m]) for m in ("pos","vel")]
        for path in ARMS:
            ok=valid[int(path[-2:])][:,j]
            v=data[path][ok,:,j]
            expected=next(z for z in means if z["path"]==path and z["group"]=="test" and z["h"]==h)
            assert len(v)==int(expected["n"])
            np.testing.assert_allclose(v.mean((0,1)),[float(expected[k]) for k in ("pos","vel")],atol=1.e-11)
            group=[z for z in seeds if z["path"]==path and z["group"]=="test" and z["h"]==h]
            assert [int(z["seed"]) for z in group]==list(SEEDS)
            np.testing.assert_allclose(v.mean(0),[[float(z[k]) for k in ("pos","vel")] for z in group],atol=1.e-11)
            if h=="end":
                f1=[2*float(z["tp"])/(2*float(z["tp"])+float(z["fp"])+float(z["fn"])) for z in group]
                np.testing.assert_allclose(np.mean(f1),float(expected["f1"]),atol=1.e-10)
    computed=paired(data,valid)
    saved=table("paired")
    assert len(computed)==len(saved)==24
    for a,b in zip(computed,saved):
        for k,v in a.items():
            if isinstance(v,str):
                assert v==b[k]
            else:
                np.testing.assert_allclose(v,float(b[k]),atol=1.e-12)
    # Independently index each sampled pair for both main endpoints. No probability weights.
    rng=np.random.default_rng(2026123433)
    block=np.stack([data[a][:,:,3,0]-data[b][:,:,3,0] for a,b in (("risk19","A019"),("hybrid32","A032"))],axis=2)
    assert valid[19][:,3].all() and valid[32][:,3].all()
    samples=[]
    for _ in range(100):
        cases=rng.integers(0,256,(500,256))
        chosen=rng.integers(0,16,(500,16))
        # Sum by source for each fixed seed, then average the drawn seeds.
        by_case=block[cases].mean(1)
        samples.append(by_case[np.arange(500)[:,None],chosen].mean(1))
    q=np.quantile(np.concatenate(samples),[.0125,.9875],axis=0)
    primaries=[v for v in computed if v["primary"]]
    assert [z["left"] for z in primaries]==["risk19","hybrid32"]
    for j,v in enumerate(primaries):
        np.testing.assert_allclose(q[:,j],[v["both_lo975"],v["both_hi975"]],atol=1.e-12)
    perf=table("performance")
    logs=table("timing")
    assert len(logs)==400 and len(perf)==5
    for row in perf:
        a=[q for q in logs if q["path"]==row["path"]]
        assert len(a)==80
        np.testing.assert_allclose(float(row["median"]),np.median([float(q["seconds"]) for q in a]))
        assert float(row["peak"])==max(float(q["peak"]) for q in a)
    gates=judge(computed,means,perf)
    summary=read("tables/summary.json")
    assert summary["seeds"]==list(SEEDS) and summary["violations"]==0
    assert summary["valid"]=={str(k):v.sum(0).tolist() for k,v in valid.items()}
    assert len(gates)==len(summary["gates"])==2
    for predicted,stored in zip(gates,summary["gates"]):
        for k,v in predicted.items():
            if isinstance(v,str) or isinstance(v,bool):
                assert v==stored[k]
            else:
                np.testing.assert_allclose(v,stored[k],atol=1.e-12)
        assert stored["support"]==(stored["hi"]<0 and stored["wins"]>=12)
        good=stored["position16"]<=.02 and stored["low_fp"]==0
        if stored["path"]=="risk19":
            good=good and stored["time_ratio"]<=1.5 and stored["memory_ratio"]<=2.0 and stored["terminal_velocity"]<=.02 and stored["f1_change"]>=-.01
        else:
            good=good and stored["terminal_velocity"]<=.05 and stored["f1_change"]>=0.
        assert stored["replicated"]==(good and stored["support"])
    assert summary["replicated"]==[z["path"] for z in gates if z["replicated"]]
    return summary


def inventory():
    receipt=read("cloud-files.json")
    assert sha(SRC/"check_storage_r.py")==receipt["program"]
    assert receipt["seal"]==sha(R/"seal.json") and receipt["panel"]==sha(R/"replica.json")
    items={"models/"+k:v for k,v in read("seal.json")["weights"].items()}
    items.update({"data/"+k:v for k,v in read("replica.json")["files"].items()})
    for seed in SEEDS:
        items[f"stats/repeat_{seed}.npz"]=read(f"score/repeat_{seed}.json")["result"]["stats_sha"]
    assert len(items)==receipt["files"]==100
    assert receipt["inventory_hash"]==hashlib.sha256(json.dumps(items,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def main(hashes=True):
    if not __debug__:
        raise RuntimeError("Run without -O")
    n=check_files(R,SRC) if hashes else 0
    usage=training(setup())
    result=numbers()
    inventory()
    loads_r.main(True)
    archive_r.main(True)
    assert result["trajectories"]==usage["scored_rollouts"] and result["substeps"]==usage["scored_substeps"]
    print("PASS",n,"files, 16 fresh chains, 25600 rollouts, 50000 paired case/seed replicates,",
          round(usage["gpu_hours"],5),"GPU h, confirmed",result["replicated"])


if __name__=="__main__":
    main()
