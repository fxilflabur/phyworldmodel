"""Validate the exported data ledger. Optionally verify all ZIP bytes outside Git."""
import argparse
from pathlib import Path
import json
import hashlib
import sys
import zipfile
import csv

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
BASE=ROOT/"results"
R=BASE/"amd_v04_runtime"
sys.path.insert(0,str(SRC.parent/"v3_p32x"))
from verifyx import sha,check_files,audit_leases


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def packages(archive=None):
    src=read(R/"package.json")
    demo=read(R/"examples.json")
    assert sha(SRC/"build4.py")==src["script"] and sha(SRC/"demo_outputs.py")==demo["program"]
    assert demo["release"]==src["package"]["sha"]
    assert len(src["backup"]["models"])==84
    files=src["package"]["files"]
    assert files["predict_ft.py"]==sha(SRC/"predict_ft.py") and files["README.txt"]==sha(SRC/"instructions.txt")
    for script in ("world4.py","transformer4.py","physics4.py"):
        assert files["engine/"+script]==sha(SRC.parent/"v4_ft"/script)
    assert {k for k in files if k.startswith("weights/")}=={f"weights/{phase}_{seed}.pt" for phase in ("ft1","ft2") for seed in range(101,117)}
    roots=[BASE/f"amd_v04_{k}" for k in ("ft","window","confirm")]
    registry={}
    for j,k in enumerate(("ft1","ft2","controls")):
        lock=roots[j]/("frozen.json" if j!=2 else "lock.json")
        assert sha(lock)==src["pins"][j]
        for name,h in read(lock)["weights"].items():
            assert src["backup"]["models"][k+"/"+name]==h
            registry[("ft","window","confirm")[j]+"/"+name]=h
    for seed in range(101,117):
        for k,path in (("ft1",f"ft/fit_C_{seed}.pt"),("ft2",f"window/refit_STE_{seed}.pt")):
            assert files[f"weights/{k}_{seed}.pt"]==registry[path]
    for k,v in demo["cases"].items():
        assert not any(v["faults"]) and v["seed"]==101 and v["prediction"]>0
        assert v["removed"]==(0 if v["record_only"] else v["prediction"])
    assert demo["mean_gap"]>0
    if archive:
        for v in (src["package"],src["backup"],demo):
            f=Path(archive)/v["name"]
            assert f.stat().st_size==v["size"] and sha(f)==v["sha"]
            with zipfile.ZipFile(f) as z:
                assert z.testzip() is None
                if v==src["package"]:
                    assert len(z.namelist())==len(files)+1
                    assert hashlib.sha256(z.read("physon-ft/manifest.json")).hexdigest()==v["manifest"]
                    for key,h in files.items():
                        assert hashlib.sha256(z.read("physon-ft/"+key)).hexdigest()==h
                if v==src["backup"]:
                    for key,h in v["models"].items():
                        assert hashlib.sha256(z.read(key)).hexdigest()==h
                if v==demo:
                    for key,r in v["cases"].items():
                        assert hashlib.sha256(z.read("examples/"+key+".npz")).hexdigest()==r["sha"]
    return registry


def inventory(items):
    for k,h in read(BASE/"amd_v04_ft/packed.json")["files"].items():
        items["features/"+k]=h
    for k,h in read(BASE/"amd_v04_confirm/panel.json")["files"].items():
        items["cases/"+k]=h
    for j in range(80):
        name=f"paired_{j}"
        items[f"scores/{name}.npz"]=read(BASE/f"amd_v04_confirm/score/{name}.json")["result"]["stats_sha"]
    q=read(R/"cloud.json")
    assert len(items)==q["files"]==244 and q["program"]==sha(SRC/"audit_cloud.py")
    assert hashlib.sha256(json.dumps(items,sort_keys=True,separators=(",",":")).encode()).hexdigest()==q["inventory_hash"]


def check_zip(archive,index,folder,hashes):
    source=Path(archive)/index["name"]
    assert source.stat().st_size==index["size"] and sha(source)==index["sha"]
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(hashes)
        assert set(z.namelist())=={folder+"/"+k for k in hashes}
        for k,v in hashes.items():
            assert hashlib.sha256(z.read(folder+"/"+k)).hexdigest()==v,k


def accelerated(archive):
    standard=read(R/"package.json")["package"]
    package=read(R/"package-cuda.json")
    assert package["script"]==sha(SRC/"build_cuda.py")
    assert standard["sha"]==package["portable"] and package["files"].items()>=standard["files"].items()
    assert len(package["files"])==len(standard["files"])+6
    settings=package["acceleration"]
    a=BASE/"amd_v04_fast"
    b=BASE/"amd_v04_memory"
    assert settings["seals"]==[sha(a/"fast.json"),sha(b/"lock.json")]
    assert settings["configuration"]==read(a/"fast.json")["config"]==read(b/"lock.json")["config"]
    assert settings["batch64"]==read(b/"lock.json")["option"]=="decoder16"
    assert read(b/"tables/summary.json")["cost64"] and read(a/"tables/summary.json")["approved"]
    for key in ("CUDA.txt","predict_cuda.py"):
        assert package["files"][key]==sha(SRC/key)
    for key in ("fast_impl.py","fused4.py","chunked.py"):
        parent="v4_memory" if key=="chunked.py" else "v4_fast"
        assert package["files"]["engine/"+key]==sha(SRC.parent/parent/key)
    text=(SRC.parent/"v4_fast/compare_fast.py").read_text(encoding="utf8")
    helpers="import torch\n\n\n"+text[text.index("def regular_scores("):text.index("def micro(")].rstrip()+"\n"
    assert package["files"]["engine/compare_fast.py"]==hashlib.sha256(helpers.encode()).hexdigest()
    record=read(R/"release-check/verifyPackage_101.json")
    assert settings["environment"]==[record["device"],record["torch"],record["cuda"],"3.8.0"]
    q=record["result"]
    assert q["clean"] and q["package"]==package["sha"] and q["qa"]==sha(SRC/"cuda_qa.py")
    assert len(q["checks"])==4 and {(k["batch"],k["origin"]) for k in q["checks"]}=={(b,o) for b in (1,64) for o in (19,32)}
    for v in q["checks"]:
        assert v["finite"] and len(v["equal"])==14 and all(v["equal"].values()) and v["events"]>0
        if v["batch"]==1:
            assert v["events"]==read(R/"examples.json")["cases"]["demo"+str(v["origin"])]["prediction"]
    for k,h in read(R/"release-check/queue.json")["sources"].items():
        assert h==sha(SRC.parent/"v3_p2"/k if k=="launch.py" else SRC/k)
    if archive:
        check_zip(archive,package,"physon-ft-cuda",dict(package["files"],**{"manifest.json":package["manifest"]}))
        with zipfile.ZipFile(Path(archive)/package["name"]) as z:
            manifest=json.loads(z.read("physon-ft-cuda/manifest.json"))
            assert manifest["acceleration"]==settings and manifest["files"]==package["files"]
            with zipfile.ZipFile(Path(archive)/standard["name"]) as base:
                portable=json.loads(base.read("physon-ft/manifest.json"))
                assert manifest["controls"]==portable["controls"] and portable["files"]==standard["files"]
                assert portable["default_stage"]==manifest["default_stage"]=="ft2"
                for k in ("ft1","ft2"):
                    for i in range(101,117):
                        record=(BASE/f"amd_v04_ft/fit-eval/validateC_{i}.json" if k=="ft1"
                                else BASE/f"amd_v04_window/refit-eval/devSTE_{i}.json")
                        assert portable["controls"][k][str(i)]==read(record)["result"]["controls"]


def experiments(archive):
    for name,count,arm in (("sensor",16,"Mask"),("motion",24,"Motion")):
        root=BASE/("amd_v04_"+name)
        index=read(R/(name+".json"))
        assert index["program"]==sha(SRC/("pack_"+name+".py"))
        assert index["lock"]==sha(root/"lock.json") and index["panel"]==sha(root/"panel.json")
        assert index["weights"]==read(root/"lock.json")["weights"] and len(index["weights"])==count
        assert index["inputs"]==len(read(root/"panel.json")["files"])==20
        assert len(index["scores"])==8
        for seed in range(101,109):
            key=f"{name}_{seed}.npz"
            assert index["scores"][key]==read(root/f"score/score{arm}_{seed}.json")["result"]["stats_sha"]
        if archive:
            check_zip(archive,index,name,dict(index["weights"],**{"lock.json":index["lock"]}))
    if archive:
        old=BASE/"amd_v03_p33r/seal.json"
        origin=read(BASE/"amd_v04_ft/sources.json")
        assert sha(old)==origin["architecture"]
        p=Path(archive)/"p33r-weights-2dbba86.zip"
        assert sha(p)==origin["archive"]
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None and len(z.namelist())==65
            assert hashlib.sha256(z.read("seal.json")).hexdigest()==sha(old)
            for k,h in read(old)["weights"].items():
                assert hashlib.sha256(z.read("models/"+k)).hexdigest()==h
        for p in Path(archive).glob("*.zip.sha256"):
            if p.name.startswith(("FT","physon-ft","p33r-weights")):
                assert sha(p.with_suffix(""))==p.read_text(encoding="utf8").split()[0]


def ledger():
    leases=[]
    records=[]
    for name in ("ft","window","confirm","fast","memory","sensor","motion","runtime"):
        folder=BASE/f"amd_v04_{name}"/"account"
        summary=audit_leases(folder.parent)
        assert not summary["astra_calls"]
        with (folder/"leases.csv").open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==summary["leases"]
        for row in rows:
            for previous in leases:
                if row["gpu"]==previous["gpu"]:
                    assert row["start"]>=previous["end"] or previous["start"]>=row["end"]
            leases.append(row)
        records.append(dict(name=name,**{k:summary[k] for k in ("leases","gpu_hours","scored_rollouts","scored_substeps","nonzero","astra_calls","peak_mib")}))
    hours=sum(v["gpu_hours"] for v in records)
    assert abs(sum(float(q["seconds"]) for q in leases)/3600-hours)<1.e-9
    quality=[q for q in records if q["name"] in ("confirm","sensor","motion")]
    engineering=[q for q in records if q["name"] in ("fast","memory")]
    assert len(leases)==177 and len(records)==8
    assert sum(q["scored_rollouts"] for q in quality)==207424
    assert sum(q["scored_rollouts"] for q in engineering)==24672
    return dict(quality_rollouts=sum(q["scored_rollouts"] for q in quality),
                quality_steps=sum(q["scored_substeps"] for q in quality),
                performance_rollouts=sum(q["scored_rollouts"] for q in engineering),
                performance_steps=sum(q["scored_substeps"] for q in engineering),
                stages=records,gpu_hours=hours,leases=len(leases),failures=sum(v["nonzero"] for v in records),
                total_rollouts=sum(v["scored_rollouts"] for v in records),steps=sum(v["scored_substeps"] for v in records),
                peak_mib=max(v["peak_mib"] for v in records),disjoint=True)


def main(archive=None,create=False):
    if not __debug__:
        raise RuntimeError("Run without -O")
    inventory(packages(archive))
    accelerated(archive)
    experiments(archive)
    total=ledger()
    if create:
        with (R/"ledger.json").open("x",encoding="utf8",newline="\n") as f:
            json.dump(total,f,sort_keys=True,indent=2,allow_nan=False)
            f.write("\n")
    else:
        assert read(R/"ledger.json")==total
        print("PASS",check_files(R,SRC),"release files")
    print("PASS 124 training checkpoints, 32 inference models, 4 demos, FT4 and FT4M release, limited-measurement archives",total)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--archive")
    p.add_argument("--create",action="store_true")
    a=p.parse_args()
    main(a.archive,a.create)
