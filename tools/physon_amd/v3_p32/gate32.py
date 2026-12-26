"""Separate generation, training, calibration, and post-lock test on untouched material fields."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import os
import sys

W=Path(os.environ["W"])
S=Path(os.environ["S"])
R=W/"records"
ARMS=("R","D","T")
SEEDS=range(42,47)


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as fp:
        for b in iter(lambda:fp.read(4<<20),b""):
            h.update(b)
    return h.hexdigest()


def persist(name,values):
    with (R/f"{name}.json").open("x",encoding="utf8") as f:
        json.dump(dict(**values,at=datetime.now(timezone.utc).isoformat()),f,indent=2,allow_nan=False)
        f.write("\n")


def success(phase,n):
    q=read(R/phase/"queue.json")
    assert not any(q["codes"].values()) and len(q["jobs"])==n
    assert all(j["status"]=="done" for j in q["jobs"])
    assert all(z["code"]==0 for z in q["leases"] if z["kind"]=="release")
    return q


def verify_data(phases):
    records={}
    for p in phases:
        q=read(R/p/"queue.json")
        for j in q["jobs"]:
            r=read(R/p/(j["name"]+".json"))["result"]
            for v in r["files"]:
                key=v["name"]
                folder="work" if key.startswith("cache_") else "data"
                assert key not in records and v.get("size",v.get("bytes",0))>0
                path=S/folder/key
                assert path.stat().st_size==v.get("size",v.get("bytes"))
                assert digest(path)==v["sha"],key
                records[key]=v["sha"]
    return records


def lock():
    for name,count in (("ref-base",1),("ref-copy",1),("ref-data",9),("cache-base",1),("cache",8),
                       ("audit",1),("bench-r1",1),("smoke",3),("fit",15),("invariant-strict",1),
                       ("speed-strict",1),("tune",15),("metric-check",1)):
        success(name,count)
    check=read(R/"metric-check/diagCheck_42.json")["result"]
    assert check["status"]=="PASS" and check["component_parity"]==48 and check["finite"] and check["no_test"]
    assert not list((S/"data").glob("test_*.pt"))
    prior=verify_data(["ref-base","ref-copy","ref-data","cache-base","cache"])
    assert len(prior)==44+36
    weights={}
    for arm in ARMS:
        for seed in SEEDS:
            fit=read(R/f"fit/fit{arm}_{seed}.json")["result"]
            cal=read(R/f"tune/tune{arm}_{seed}.json")["result"]
            w=f"{arm}_{seed}.pt"
            c=f"{arm}_{seed}.json"
            weights[w]=digest(S/"models"/w)
            weights[c]=digest(S/"models"/c)
            assert weights[w]==fit["weights"]==cal["fit_hash"]
            assert weights[c]==cal["final_hash"]
            assert cal["settings"]["scale"] in (.5,.75,1,1.5,2)
            assert cal["settings"]["threshold"] in (.25,.4,.55,.7,.85)
    programs={str(f.relative_to(W)):digest(f) for k in ("src","protocol") for f in sorted((W/k).glob("*")) if f.is_file()}
    assert all(("src/"+f+".py") in programs for f in ("engine32","regions32","run32","score32","analysis32","gate32"))
    persist("freeze",dict(status="LOCKED_BEFORE_PANEL",weights=weights,programs=programs,train_data=prior,
                          seeds=list(SEEDS),arms=ARMS,primary=["record","write"],origin=76,
                          ns=10000,resampling_seed=2026122732))
    print("LOCKED",len(weights),len(prior),len(programs),flush=True)


def check_seal():
    sealed=read(R/"freeze.json")
    assert sealed["status"]=="LOCKED_BEFORE_PANEL"
    for key,h in sealed["programs"].items():
        assert digest(W/key)==h,key
    for key,h in sealed["weights"].items():
        assert digest(S/"models"/key)==h,key
    return sealed


def panel():
    sealed=check_seal()
    q=success("test-data",5)
    assert sealed["at"]<q["registered"]
    assert sorted(j["seed"] for j in q["jobs"])==[11,12,13,14,15]
    records=verify_data(["test-data"])
    assert len(records)==20 and set(records)=={f"test_{j:04d}.pt" for j in range(0,320,16)}
    assert not set(records)&set(sealed["train_data"])
    import torch
    modes=[]
    seeds=[]
    for name in sorted(records):
        f=S/"data"/name
        assert digest(f)==records[name]
        z=torch.load(f,map_location="cpu",mmap=True,weights_only=True)
        modes.extend(z["mode"].tolist())
        seeds.extend(z["material_id"].tolist())
    assert seeds==list(range(1190000,1190320))
    assert [modes[:256].count(i) for i in range(4)]==[64]*4
    assert [modes[256:].count(i) for i in range(4)]==[16]*4
    persist("panel",dict(files=records,freeze_hash=digest(R/"freeze.json"),nominal=256,low=64,
                         nominal_per_mode=64,low_per_mode=16,first_seed=1190000,last_seed=1190319))
    print("PANEL_LOCKED",len(seeds),"split 256 + 64")


if __name__=="__main__":
    assert __debug__
    {"lock":lock,"panel":panel,"check":check_seal}[sys.argv[1]]()
