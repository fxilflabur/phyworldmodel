"""Audit the independent FT11-14 kit against pinned research files and the previous portable release."""
import csv
import sys
import json
import zipfile
import argparse
import hashlib
from pathlib import Path
import os
import subprocess
import numpy as np

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
F=SRC.parent/"v4_fusion"
W=TOP/"results/amd_v04_fusion"
K=TOP/"results/amd_v04_fusekit"
sys.path.insert(0,str(SRC.parent/"v4_ft"))
from verify4 import audit_leases,read,sha,check_files,check_queue,result


def accounting(stages):
    totals=[]
    boxes=[]
    for label,r in stages:
        v=audit_leases(r)
        with (r/"account/leases.csv").open(encoding="utf8",newline="") as f:
            records=list(csv.DictReader(f))
        assert v["leases"]==len(records)
        for row in records:
            entries=read(r/row["phase"]/"queue.json")["leases"]
            begin,end=[e for e in entries if e["worker"]==row["worker"]]
            assert begin["gpu"]==end["gpu"]==int(row["gpu"])
            assert (begin["at"],end["at"])==(row["start"],row["end"])
            assert float(row["seconds"])==end["seconds"]
            for x in boxes:
                if x["gpu"]==row["gpu"]:
                    assert x["start"]>=row["end"] or x["end"]<=row["start"]
            boxes.append(row)
        assert v["script_sha"]==sha(SRC.parent/"v3_p32x/budgetx.py")
        totals.append(dict(stage=label,**{k:v[k] for k in ("leases","gpu_hours","peak_mib","nonzero","scored_rollouts",
                                                          "scored_substeps","astra_calls")}))
    hours=sum(t["gpu_hours"] for t in totals)
    assert abs(hours-sum(float(row["seconds"]) for row in boxes)/3600.)<1.e-9
    return dict(stages=totals,leases=len(boxes),hours=hours,nonzero=sum(v["nonzero"] for v in totals),
                steps=sum(v["scored_substeps"] for v in totals),rollouts=sum(v["scored_rollouts"] for v in totals),
                peak_mib=max(v["peak_mib"] for v in totals),astra_calls=0,overlap=False)


def inventory():
    before=W.parent/"amd_v04_wavekit"
    old=read(before/"package.json")["meta"]["files"]
    previous=read(W.parent/"amd_v04_delivery/package.json")
    base=dict(old,**previous["index"]["files"])
    base["revision.json"]=previous["revision"]
    q=read(K/"package.json")
    lock=read(W/"lock.json")
    m=q["meta"]
    assert m["previous"]==previous["sha"] and m["lock"]==sha(W/"lock.json")
    assert m["seeds"]==lock["seeds"] and m["settings"]==lock["settings"]
    assert q["program"]==sha(SRC/"pack14.py")
    files=m["files"]
    assert {k[6:]:v for k,v in files.items() if k.startswith("prior/")}==base
    assert {k[8:]:v for k,v in files.items() if k.startswith("weights/")}==lock["weights"]
    assert sum(k.endswith(".pt") for k in files)==120
    assert len(files)==425 and len([k for k in files if k.startswith("samples/")])==253
    for name,h in files.items():
        if name.startswith("model/"):
            assert h==lock["programs"]["src/"+name[6:]]
    assert files["suite14.py"]==sha(SRC/"suite14.py") and files["QUICKSTART.txt"]==sha(SRC/"QUICKSTART.txt")
    assert m["steps"]==[8,20,32,44,56,68,80,96]
    for camera in range(3):
        for ch in ("rgb","depth"):
            assert len({files[f"samples/{g}/cam{camera}/{ch}_008.png"] for g in ("ft14","alt0","alt1","alt2")})==1
    return q
def isolated(folder,scripts,config,examples,phase,checker):
    q=check_queue(folder,phase,4)
    checks={}
    paths={}
    for stage in range(11,15):
        job=next(j for j in q["jobs"] if j["name"]==f"release{stage}_101")
        row=result(folder,phase,job["name"])
        assert row["seed"]==101 and row["source"]=="dev" and row["isolated"]
        assert row["reference"]==sha(scripts/"downstream.py") and row["runner"]==sha(scripts/checker)
        assert row["status"]=="PASS" and row["package"]==config["sha"]
        assert row["n"]==(16 if stage==14 else 64) and row["work_units"]==2*row["n"]*len(row["fields"])
        for name,items in row["fields"].items():
            assert {"x","first","v","violations","residual"}<=items.keys() and all(items.values())
            if stage==14:
                assert {"branch_first","branch_x","probabilities","hypothesis"}<=items.keys()
            checks[(stage,name)]=len(items)
        for name,h in row["examples"].items():
            assert name.startswith(f"ft{stage}_") and name not in paths and examples["files"][name]==h
            paths[name]=h
    return checks,paths


def primary():
    pkg=inventory()
    original=read(K/"qa/queue.json")
    assert len(original["jobs"])==4 and all(j["status"]=="failed" and j["error"]=="NameError" for j in original["jobs"])
    assert original["finished"]<read(K/"qa-r1/queue.json")["registered"]
    eg=read(K/"examples.json")
    assert eg["parent"]==pkg["sha"] and eg["script"]==sha(SRC/"close14.py")
    fields,paths=isolated(K,SRC,pkg,eg,"qa-r1","check14.py")
    assert len(fields)==18 and sum(fields.values())==242 and len(paths)==28
    assert set(pkg["demo"])=={"ft13","ft14","alt0","alt1","alt2"}
    paths.update({k+"_reference.npz":v["hash"] for k,v in pkg["demo"].items()})
    paths["sheet_reference.npz"]=read(W.parent/"amd_v04_delivery/examples.json")["files"]["paper_ref.npz"]
    assert paths==eg["files"]
    return pkg,eg


def compare_zip(folder,receipt,tree,files):
    source=folder/receipt["name"]
    assert sha(source)==receipt["sha"] and source.stat().st_size==receipt["size"]
    side=source.with_name(source.name+".sha256")
    if side.exists():
        assert side.read_text(encoding="utf8").split()[0]==receipt["sha"]
    with zipfile.ZipFile(source) as archive:
        assert not archive.testzip() and len(archive.namelist())==len(files)
        assert set(archive.namelist())=={tree+"/"+k for k in files}
        for name,h in files.items():
            key=tree+"/"+name
            assert hashlib.sha256(archive.read(key)).hexdigest()==h and sha(folder/key)==h,key


def examples(folder,paths):
    shots=folder/"replays"
    with np.load(folder/"physon-fusion/samples/ft14.npz",allow_pickle=False) as z:
        assert set(z.files)=={"x","v","shell","mass","materials"}
        assert (z["mass"]==1.18).all() and (z["shell"]==-1).sum()==36
    for name in paths:
        if name.endswith("_reference.npz"):
            continue
        with np.load(shots/name,allow_pickle=False) as z:
            assert not z["violations"].any() and np.isfinite(z["x"]).all() and np.isfinite(z["v"]).all()
            stage=int(name[2:4])
            if stage==14:
                tag=name.split("_")[1]
                assert z["probabilities"].shape==(1,8,4)
                prob=z["probabilities"][0]
                np.testing.assert_allclose(prob.sum(-1),1.,atol=1e-6)
                np.testing.assert_allclose(prob[:2],.25,atol=1e-6)
                winner=int(prob[-1].argmax())
                assert int(z["hypothesis"][0])==winner
                np.testing.assert_array_equal(z["x"][0],z["branch_x"][0,winner])
                np.testing.assert_array_equal(z["first"][0],z["branch_first"][0,winner])
                for j,t in enumerate((8,20,32,44,56,68,80,96)):
                    np.testing.assert_array_equal(z["online_x"][0,j],z["branch_x"][0,int(prob[j].argmax()),t//4])
            else:
                tag="ft13" if stage==13 else "sheet"
            with np.load(shots/(tag+"_reference.npz"),allow_pickle=False) as ref:
                assert z["x"].shape==ref["x"].shape
                np.testing.assert_array_equal(z["x"][:,0],ref["x"][:,0])
            if stage>=13:
                closure=z["energy"][:,-1]-z["energy"][:,0]-z["correction"]-z["work"]
                assert abs(closure/z["energy"][:,0]).max()<2e-5 and z["residual"].max()<2e-5
            if stage==11:
                assert abs(z["work"][:,-2:]).max()<2e-6
    with np.load(shots/"ft13_open.npz") as a,np.load(shots/"ft13_log.npz") as b:
        assert all(np.array_equal(a[k],b[k]) for k in ("x","v","first","impulse","contact"))
    for k in ("drop","drop_contact"):
        with np.load(shots/f"ft13_{k}.npz") as z:
            for j in range(8):
                assert not z["seen"][0,j,:,j%3].any() and not z["mix"][0,j,:,j%3].any()


if __name__=="__main__":
    assert __debug__
    primary()
    print("PASS first deployment, 18 paths and 242 output fields")
