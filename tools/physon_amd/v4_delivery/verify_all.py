"""Offline FT8 through FT10 acceptance, independent release and cross-stage GPU accounting."""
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
R=BASE/"amd_v04_delivery"
sys.path.insert(0,str(SRC.parent/"v4_ft"))
from verify4 import audit_leases,check_files,sha,read,result,check_queue

STAGES=("wave","wavekit","revision","delivery")
W,K,V,D=[BASE/("amd_v04_"+k) for k in STAGES]
KS=SRC.parent/"v4_wavekit"


def inventory():
    data=read(K/"inventory.json")
    assert data["lock"]==sha(W/"lock.json") and data["program"]==sha(KS/"closekit.py")
    files={"models/"+k:v for k,v in read(W/"lock.json")["weights"].items()}
    p=read(W/"panel.json")
    for prefix,mapping in (("data",p["files"]),("data",p["volumes"]),("work",read(W/"prepared.json")["files"])):
        files.update({prefix+"/"+k:(v["sha"] if isinstance(v,dict) else v) for k,v in mapping.items()})
    for j in check_queue(W,"score",48)["jobs"]:
        name=j["name"]
        files["stats/"+name.replace("score10_","solid_")+".npz"]=result(W,"score",name)["hash"]
    files.update({"work/"+v["name"]:v["sha"] for v in result(W,"pilot-r1","probe10_101")["cache"]})
    assert len(files)==172 and files==data["hashes"]
    extra=read(D/"inventory.json")
    assert extra["key"]==sha(V/"lock.json") and extra["program"]==sha(SRC/"finalize.py")
    second={"data/"+k:v["sha"] for k,v in read(V/"panel.json")["files"].items()}
    for j in check_queue(V,"score",16)["jobs"]:
        name=j["name"]
        second["stats/"+name+".npz"]=result(V,"score",name)["hash"]
    assert len(second)==44 and second==extra["files"]
    return {"files":len(files)+len(second),"bytes":data["bytes"]+extra["bytes"]}


def parallelism():
    summary={}
    for root,stage in ((W,"pilot"),(W,"fit"),(W,"score"),(V,"score")):
        q=read(root/stage/"queue.json")
        jobs=[x for x in q["jobs"] if "started" in x and "finished" in x]
        counts=[]
        for row in jobs:
            active=[x for x in jobs if x["started"]<=row["started"]<x["finished"]]
            assert len(active)==len({x["slot"] for x in active})
            counts.append(len(active))
        workers=q["workers"]+(read(W/"extra/queue.json")["workers"] if root==W and stage=="score" else 0)
        name=root.name.split("_")[-1]+"/"+stage
        summary[name]=dict(requested_workers=workers,peak_concurrent_jobs=max(counts),wall_s=q["wall_s"],
                           slots=sorted({x["slot"] for x in jobs}),jobs=len(q["jobs"]))
    assert [x["peak_concurrent_jobs"] for x in summary.values()]==[3,6,4,8]
    return summary


def ledger():
    slots=[]
    totals=[]
    for label,root in zip(STAGES,(W,K,V,D)):
        use=audit_leases(root)
        with (root/"account/leases.csv").open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==use["leases"]
        for r in rows:
            q=read(root/r["phase"]/"queue.json")
            a,b=[item for item in q["leases"] if item["worker"]==r["worker"]]
            assert str(a["gpu"])==r["gpu"] and (a["at"],b["at"])==(r["start"],r["end"])
            assert abs(b["seconds"]-float(r["seconds"]))<1e-6 and int(r["code"])==b["code"]
            for t in slots:
                if r["gpu"]==t["gpu"]:
                    assert r["start"]>=t["end"] or r["end"]<=t["start"]
            slots.append(r)
        totals.append(dict(stage=label,**{k:use[k] for k in ("leases","nonzero","gpu_hours","scored_rollouts",
                                                             "scored_substeps","peak_mib","astra_calls")}))
    hours=sum(x["gpu_hours"] for x in totals)
    assert abs(hours-sum(float(r["seconds"]) for r in slots)/3600)<1.e-9
    n=sum(x["scored_rollouts"] for x in totals)
    steps=sum(x["scored_substeps"] for x in totals)
    assert len(slots)==51 and n==448*8*(8+7+4+8+5)==114688
    assert steps==448*8*((8+7+8+5)*128+4*160)==15138816
    assert not any(x["astra_calls"] for x in totals)
    assert sum(x["nonzero"] for x in totals)==1
    return dict(stages=totals,hours=hours,cases=448*3,trajectories=n,steps=steps,leases=len(slots),overlap=False,
                nonzero=1,scored_violations=0,maximum_mib=max(x["peak_mib"] for x in totals),cloud=inventory(),parallel=parallelism(),
                astra_calls=0,prior="b1c9bdb70b4f6edee4af08bde7754b693bf8f086")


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
    m0=read(K/"package.json")
    m=read(D/"package.json")
    base=m0["meta"]
    before=read(BASE/"amd_v04_release7/package.json")
    assert m0["script"]==sha(KS/"package_wave.py") and m["program"]==sha(SRC/"finalize.py")
    assert base["lock"]==sha(W/"lock.json") and base["parent"]==before["sha"]
    assert base["seeds"]==list(range(101,109)) and base["confidence"]==read(W/"strategy.json")["confidence"]
    files=dict(base["files"])
    old=dict(before["meta"]["files"],**{"manifest.json":before["manifest"]})
    assert {k[7:]:h for k,h in files.items() if k.startswith("frozen/")}==old
    lock=read(W/"lock.json")
    assert {k[8:]:h for k,h in files.items() if k.startswith("weights/")}==lock["weights"]
    assert len(lock["weights"])==40 and sum(k.endswith(".pt") for k in files)==80
    assert len(files)==118 and files["sample/observed.npz"]==files["frozen/sample.npz"]
    for k in ("state8","camera9","tracker9","bodies10","dynamics10","material10"):
        assert files["model/"+k+".py"]==lock["programs"]["src/"+k+".py"]
    for k in ("README.txt","suite.py"):
        assert files[k]==sha(KS/k)
    demo=base["demo"]
    assert demo["rgb_equal"] and demo["frames"]==[32,36,40,44,48] and demo["parent"]==4507301
    xs=sorted((n,i) for i,n in enumerate(demo["generated_counts"]) if n>0)
    assert demo["volume_index"]==xs[len(xs)//2][1]==4
    v=read(V/"lock.json")
    assert m["previous"]==m0["sha"] and m["index"]["settings"]==v["policy"]
    assert m["index"]["lock"]==sha(V/"lock.json") and m["index"]["base"]==v["parent"]==base["lock"]
    assert m["index"]["files"]=={"manifest.json":m0["manifest"],"model/revision8.py":v["programs"]["src/revision8.py"],
                                 "OBSERVATIONS.txt":sha(SRC/"OBSERVATIONS.txt"),"revised.py":sha(SRC/"revised.py")}
    files.update(m["index"]["files"])
    files["revision.json"]=m["revision"]
    assert len(files)==123
    first=read(K/"examples.json")
    examples=read(D/"examples.json")
    assert first["program"]==sha(KS/"closekit.py") and examples["script"]==sha(SRC/"wrap.py")
    assert examples["previous"]==first["sha"]
    paths={k+"_ref.npz":v for k,v in demo["reference"].items()}
    methods={8:{"HR","HOLD","REVISE","ENERGY"},9:{"S","V","D","VD","A","VD8"},
             10:{"multi","homogeneous","ghost","uncut"}}
    check_queue(K,"qa",3)
    check_queue(D,"qa",2)
    n=0
    for s,target in methods.items():
        row=result(K,"qa",f"check{s}_101")
        assert row["status"]=="PASS" and row["release"]==m0["sha"] and row["source"]=="dev"
        assert row["runner"]==sha(KS/"downstream.py") and row["check"]==sha(KS/"isolated.py")
        assert row["seed"]==101 and row["n"]==64 and row["isolated"] and row["video_checked"]==(s==9)
        assert set(row["fields"])==target and set(row["illustrations"])==target|({"OPEN"} if s==8 else set())
        for check in row["fields"].values():
            assert {"x","v","first","violations","residual"}<=check.keys() and all(check.values())
            n+=len(check)
        paths.update({f"ft{s}/"+k+".npz":h for k,h in row["illustrations"].items()})
    assert paths==first["files"] and len(paths)==17
    for s,target in ((8,{"SHARP","LATCH"}),(9,{"VDR"})):
        row=result(D,"qa",f"fix{s}_101")
        assert row["status"]=="PASS" and row["package"]==m["sha"] and row["source"]=="dev"
        assert row["reference"]==sha(SRC/"downstream.py") and row["checker"]==sha(SRC/"verify_output.py")
        assert set(row["checks"])==set(row["examples"])==target and row["work_units"]==len(target)*128
        for check in row["checks"].values():
            assert {"x","v","first","violations","residual","released","risk"}<=check.keys() and all(check.values())
            n+=len(check)
        paths.update({f"ft{s}/"+k+".npz":h for k,h in row["examples"].items()})
    assert examples["files"]==paths and len(paths)==20
    cpu=read(D/"portable.json")
    assert cpu["program"]==sha(SRC/"portable.py") and cpu["package"]==m["sha"]
    assert cpu["seed"]==101 and cpu["device"]=="cpu"
    assert set(cpu["trials"])=={"VD","LATCH","VDR","multi"}
    for k,row in cpu["trials"].items():
        stage={"LATCH":8,"VD":9,"VDR":9,"multi":10}[k]
        assert row["example"]==paths[f"ft{stage}/{k}.npz"]
        assert not row["violations"] and not row["terminal_changes"]
        assert not row.get("seen_changes",0) and not row.get("released_changes",0)
        assert len(row["changed"])==int(k=="VDR")
    change=cpu["trials"]["VDR"]["changed"][0]
    assert (change["edge"],change["cpu"],change["gpu"])==(11133,204,203)
    if folder is not None:
        compare_zip(folder,m,"physon-lab",files)
        compare_zip(folder,examples,"examples",paths)
        kit=folder/"physon-lab"
        assert read(kit/"manifest.json")==base and read(kit/"revision.json")==m["index"]
        with np.load(kit/"sample/start.npz",allow_pickle=False) as z:
            assert set(z.files)=={"x","A","rate","ramp","first"} and z["x"].shape==(1,33,1600,2)
            assert ((z["first"]<=128)|(z["first"]==257)).all()
            known=z["first"]
        with np.load(kit/"sample/observed.npz",allow_pickle=False) as z:
            assert not (z["broken"]&~z["known"]).any() and not z["xy"][~z["seen"]].any()
        for name in paths:
            if name.endswith("_ref.npz"):
                continue
            solid=name.startswith("ft10/")
            with np.load(folder/"examples"/name,allow_pickle=False) as z:
                ref=folder/"examples"/("solid_ref.npz" if solid else "paper_ref.npz")
                with np.load(ref,allow_pickle=False) as reference:
                    assert np.array_equal(z["x"][:,0],reference["x"][:,0])
                    errors=np.linalg.norm(z["x"]-reference["x"],axis=-1).mean(2)[0]
                assert not z["violations"].any() and np.isfinite(errors).all() and np.isfinite(z["v"]).all()
                if name in first["metrics"]:
                    np.testing.assert_allclose(errors,first["metrics"][name]["error"],rtol=1e-5,atol=1e-8)
                if not solid:
                    assert np.array_equal((z["first"]<=256)&(known==257),z["cause"]>0)
                    if "tentative_history" in z:
                        assert not np.any(z["tentative_history"]&(z["first_history"]<=256))
                        assert ((z["confidence_history"]>=0)&(z["confidence_history"]<=1)).all()
    return n


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,help="directory with final ZIPs, both expanded trees and offline lab")
    p.add_argument("--tests",action="store_true",help="exercise synthetic microcases with CPU PyTorch")
    p.add_argument("--create-ledger",action="store_true")
    a=p.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Assertions required")
    folder=a.archive.resolve(strict=True) if a.archive else None
    total=ledger()
    n=release(folder)
    if a.create_ledger:
        with (D/"ledger.json").open("x",encoding="utf8",newline="\n") as f:
            json.dump(total,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n")
        print("LEDGER",total,n,"verified fields")
        return
    assert total==read(D/"ledger.json")
    print("PASS delivery",check_files(K,KS)+check_files(D,SRC),"files, 80 weight files, 17 isolated paths,",
          n,"fields, 18 illustrations and 216 cloud receipts",flush=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    def run(path,*args):
        subprocess.run([sys.executable,"-B","-X","utf8",str(SRC.parent/path),*args],env=env,cwd=ROOT,check=True)
    run("v4_wave/verify_wave.py")
    run("v4_revision/verify_revision.py")
    run("v4_delivery/diagnostics.py")
    run("v4_delivery/build_lab.py","--check",*(["--archive",str(folder)] if folder else []))
    if a.tests:
        run("v4_delivery/test_wave.py")
    print("PASS FT8/9/10 + FT8R/9R",total["trajectories"],"rollouts,",total["steps"],"substeps,",total["hours"],"GPU hours")


if __name__=="__main__":
    main()
