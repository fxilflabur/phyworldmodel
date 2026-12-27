"""Offline FT7 acceptance, independent release and cross-stage GPU accounting."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
import numpy as np

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
BASE=ROOT/"results"
R=BASE/"amd_v04_release7"
sys.path.insert(0,str(SRC.parent/"v4_ft"))
from verify4 import audit_leases,check_files,sha,read,result,check_queue

STAGES=("observer","ft7b","ft7c","ft7d","release7")
KEYS=("FT7","FT7B","FT7C","FT7D")


def directory(name):
    return BASE/("amd_v04_"+name)


def inventory():
    x=read(R/"inventory.json")
    assert x["program"]==sha(SRC/"inventory7.py")
    total=0
    for j,k in enumerate(KEYS):
        root=directory(STAGES[j])
        r=x["stages"][k]
        for key in ("lock","panel","summary"):
            assert r[key]==sha(root/("tables/summary.json" if key=="summary" else key+".json"))
        files={"data/"+n:row["sha"] for n,row in read(root/"panel.json")["files"].items()}
        if j in (0,2):
            files.update({"models/"+n:h for n,h in read(root/"lock.json")["weights"].items()})
        for item in read(root/"score/queue.json")["jobs"]:
            key=("observer","trial","transfer","final")[j]
            files[f'stats/{key}_{item["seed"]}.npz']=result(root,"score",item["name"])["score_hash"]
        assert files==r["sha"] and len(files)==r["files"]
        total+=len(files)
    assert total==x["files"]==248
    assert x["bytes"]==sum(v["bytes"] for v in x["stages"].values())
    axis=read(R/"axis.json")
    assert axis["code"]==sha(SRC/"axis7.py")
    assert sum(axis["tally"][k]["n"] for k in KEYS)==1792
    assert all(axis["tally"][k]["changed"]==0 and axis["tally"][k]["maximum"]==0 for k in KEYS)
    for g in ("fit","dev","cal"):
        z=axis["tally"][g]
        assert z["changed"]==z["match_after_rounding"]==z["n"] and z["maximum"]>0
    return total


def ledger():
    all_rows=[]
    totals=[]
    for label in STAGES:
        root=directory(label)
        use=audit_leases(root)
        with (root/"account/leases.csv").open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==use["leases"]
        for r in rows:
            for t in all_rows:
                if r["gpu"]==t["gpu"]:
                    assert r["start"]>=t["end"] or r["end"]<=t["start"]
            all_rows.append(r)
        totals.append(dict(stage=label,**{k:use[k] for k in ("leases","nonzero","gpu_hours","scored_rollouts",
                                                             "scored_substeps","peak_mib","astra_calls")}))
    hours=sum(x["gpu_hours"] for x in totals)
    assert abs(hours-sum(float(r["seconds"]) for r in all_rows)/3600)<1.e-9
    n=sum(x["scored_rollouts"] for x in totals)
    steps=sum(x["scored_substeps"] for x in totals)
    assert len(all_rows)==110 and n==292352 and steps==128*n==37421056
    assert not any(x["astra_calls"] for x in totals)
    assert sum(x["nonzero"] for x in totals)==10
    return dict(stages=totals,hours=hours,cases=1792,trajectories=n,steps=steps,leases=len(all_rows),overlap=False,
                nonzero=10,scored_violations=0,maximum_mib=max(x["peak_mib"] for x in totals),
                astra_calls=0,prior="52a814a8e00a94708d7511aa689d765ec9fa510d")


def compare_zip(folder,receipt,prefix,files):
    z=folder/receipt["name"]
    assert z.stat().st_size==receipt["size"] and sha(z)==receipt["sha"]
    with zipfile.ZipFile(z) as archive:
        assert archive.testzip() is None and len(archive.namelist())==len(files)
        assert set(archive.namelist())=={prefix+"/"+k for k in files}
        for key,h in files.items():
            name=prefix+"/"+key
            assert hashlib.sha256(archive.read(name)).hexdigest()==h
            assert sha(folder/name)==h
    checksum=folder/(z.name+".sha256")
    if checksum.exists():
        assert checksum.read_text(encoding="utf8").split()[0]==receipt["sha"]


def release(folder):
    meta=read(R/"package.json")
    manifest=meta["meta"]
    assert meta["program"]==sha(SRC/"build7.py")
    locks=[directory(k)/"lock.json" for k in STAGES[:4]]
    assert manifest["seals"]==[sha(path) for path in locks]
    files=manifest["files"]
    assert len(files)==55 and sum(k.startswith("weights/") for k in files)==40
    assert files["stream7.py"]==sha(SRC/"stream7.py") and files["README.txt"]==sha(SRC/"README.txt")
    cuda=read(BASE/"amd_v04_runtime/package-cuda.json")
    for k,h in cuda["files"].items():
        if k.startswith("engine/") or k=="mesh.npz":
            assert files[k]==h
    assert manifest["acceleration"]==cuda["acceleration"]
    original=read(locks[0])
    heads=read(locks[2])
    for k in ("observer7","engine7","history7"):
        owner=heads if k=="history7" else original
        assert files[f"engine/{k}.py"]==owner["programs"][f"src/{k}.py"]
    for s in range(101,109):
        for k in ("FT2","FT6"):
            assert files[f"weights/core_{k}_{s}.pt"]==original["prior"][k][str(s)]
            assert files[f"weights/observer_{k}_{s}.pt"]==original["weights"][f"{k}_{s}.pt"]
        assert files[f"weights/Heads_{s}.pt"]==heads["weights"][f"Heads_{s}.pt"]
    assert original["policies"]==manifest["policies"]
    d=directory("ft7d")/"tables/summary.json"
    assert manifest["decision"]==sha(d) and manifest["default"]==read(d)["recommended"]=="HR"
    assert any(x["status"]=="failed" for x in read(R/"deliver/queue.json")["jobs"])
    check_queue(R,"release-r1",2)
    for arm in ("qaMain","qaDev"):
        y=result(R,"release-r1",arm+"_101")
        assert y["status"]=="PASS" and y["source"]==meta["sha"]
        assert y["checker"]==sha(SRC/"check_package7.py") and y["reference"]==sha(SRC/"downstream.py")
        assert y["n"]==64 and y["isolated"] and len(y["checks"])==7
        assert all(x["equal"] and x["finite"] and all(x["fields"].values()) for x in y["checks"])
        if arm=="qaMain":
            assert y["action"]["original_axis_delta"]==0 and y["action"]["archived"]
        else:
            assert y["action"]["original_axis_delta"]>0 and y["action"]["aligned_development"]
    demo=read(R/"examples.json")
    assert demo["source"]==meta["sha"] and demo["script"]==sha(SRC/"showcase7.py")
    assert demo["reference"]==manifest["demo"]["demo_reference"] and len(demo["cases"])==17
    assert result(R,"deliver","demoRelease_101")["demo"]==sha(R/"examples.json")
    if folder is None:
        return
    compare_zip(folder,meta,"physon-observer",dict(files,**{"manifest.json":meta["manifest"]}))
    assert read(folder/"physon-observer/manifest.json")==manifest
    outputs={k+".npz":v["hash"] for k,v in demo["cases"].items()}
    outputs["reference.npz"]=demo["reference"]
    compare_zip(folder,demo,"demo",outputs)
    with np.load(folder/"demo/reference.npz",allow_pickle=False) as z:
        target=z["x"]
    with np.load(folder/"physon-observer/sample.npz",allow_pickle=False) as z:
        assert set(z.files)=={"x","A","rate","ramp","first","times","seen","known","broken","xy"}
        assert z["x"].shape==(1,33,1600,2)
        assert ((z["first"]<=128)|(z["first"]==257)).all()
        assert not (z["broken"]&~z["known"]).any()
        assert not z["xy"][~z["seen"]].any()
        base=z["first"]
    for k,v in demo["cases"].items():
        with np.load(folder/"demo"/(k+".npz"),allow_pickle=False) as z:
            assert not z["violations"].any() and np.isfinite(z["x"]).all()
            assert np.array_equal((z["first"]<=256)&(base==257),z["cause"]>0)
            assert np.array_equal(z["live"],z["first"]>256)
            assert [int((z["cause"]==i).sum()) for i in (1,2,3)]==[v[t] for t in ("predicted","reported","inferred")]
            err=np.linalg.norm(target[:,-1]-z["x"][:,-1],axis=-1).mean()
            assert abs(v["end"]-err)<1.e-7


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,help="folder with two ZIPs, their extracted directories and the offline lab")
    p.add_argument("--tests",action="store_true",help="also run synthetic CPU tests (PyTorch and SciPy)")
    p.add_argument("--create-ledger",action="store_true")
    a=p.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Do not disable assertion checks")
    folder=a.archive.resolve(strict=True) if a.archive else None
    total=ledger()
    count=inventory()
    release(folder)
    if a.create_ledger:
        with (R/"ledger.json").open("x",encoding="utf8",newline="\n") as f:
            json.dump(total,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
        print("LEDGER",total)
        return
    assert total==read(R/"ledger.json")
    print("PASS FT7 delivery",check_files(R,SRC),"files, 40 model files, 17 examples,",count,"cloud receipts",flush=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    def run(path,*args):
        subprocess.run([sys.executable,"-B","-X","utf8",str(SRC.parent/path),*args],env=env,cwd=ROOT,check=True)
    for k,file in (("observer","verify7"),("ft7b","verify7b"),("ft7c","verify7c"),("ft7d","verify7d")):
        run(f"v4_{k}/{file}.py")
    run("v4_release7/build_review7.py","--check")
    if folder is not None:
        run("v4_release7/build_review7.py","--check","--archive",str(folder))
    if a.tests:
        run("v4_observer/test_observer7.py")
        run("v4_release7/test_stream7.py")
    print("PASS FT7 offline audit",total["trajectories"],"trajectories,",total["leases"],"leases,",total["hours"],"GPU hours")


if __name__=="__main__":
    main()
