"""Offline, NumPy-only integrity and pre-test selection audit."""
import json
import csv
import sys
from pathlib import Path
from statistics import mean
import numpy as np

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
R=TOP/"results/amd_v04_ft"
sys.path.insert(0,str(SRC.parent/"v3_p32x"))
from verifyx import audit_leases,check_files,pinned,sha


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def result(root,phase,key):
    return read(root/phase/(key+".json"))["result"]


def table(root,file):
    with (root/"tables"/(file+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def check_queue(root,phase,count):
    q=read(root/phase/"queue.json")
    assert not any(q["codes"].values()) and not q["astra_calls"]
    assert len(q["jobs"])==count and all(z["status"]=="done" for z in q["jobs"])
    return q


def policy(check):
    assert check["source"]==["cal","dev"]
    assert check["limits"]==[.125,.25,.4,.65,1.,1.6,2.8]
    assert check["scales"]==[.25,.5,1.,2.,4.,8.,16.,32.,64.]
    for key in ("76","128"):
        denom=(.0025,.009,.021,.016,.009,.65) if key=="76" else (.003,.007,.012,.014,.006,.25)
        level=check["summary"][key]
        grid=level["calibration"]["grid"]
        assert [q["limit"] for q in grid]==check["limits"]
        for row in grid:
            assert row["scale"]==check["scales"][int(np.argmin(row["nll"]))]
            assert row["timing"]["n"]==64 and row["timing"]["steps"]==256-int(key)
        for score in [q["score"] for q in grid]+list(level["dev"].values()):
            items=[score["p8"],score["p16"],score["end"],score["velocity"],score["window"],1.-score["f1"]]
            loss=sum(z*w/d for z,w,d in zip(items,(.1,.2,.25,.2,.1,.15),denom))
            np.testing.assert_allclose(score["criteria"],loss,atol=1.e-11)
        best=min(grid,key=lambda v:(v["score"]["criteria"],v["limit"]))
        assert check["controls"][key]=={k:best[k] for k in ("limit","scale")}
        for z in [r["timing"] for r in grid]+[r["timing"] for r in level["dev"].values()]:
            assert z["finite"] and z["violations"]==0 and max(z["residual"])<=32*np.finfo(np.float32).eps
    np.testing.assert_allclose(check["objective"],mean(q["dev"]["write"]["criteria"] for q in check["summary"].values()))


def verify_sources():
    old=R.parent/"amd_v03_p33r"
    v=read(R/"sources.json")
    assert sha(old/"seal.json")==v["architecture"] and v["n_control_files"]==64
    physics=R.parent/"amd_v03_p32/freeze.json"
    assert sha(physics)==v["physics"]
    refs=read(physics)["train_data"]
    assert len(v["raw"])==44 and all(k.startswith(("fit_","cal_","dev_","release_")) and refs[k]==h for k,h in v["raw"].items())
    packed=read(R/"packed.json")
    assert packed["sources"]==sha(R/"sources.json")
    files={}
    for phase,count in (("pack-one",1),("pack-pipe",1),("pack",7)):
        for j in check_queue(R,phase,count)["jobs"]:
            t=result(R,phase,j["name"])
            assert not set(t["features"])&set(t["targets"])
            assert set(t["targets"])=={"unit","event","mag","force","inc"}
            assert "v" not in t["features"] and len(t["files"])==4
            for f in t["files"]:
                assert f["size"]>0 and f["batch"]==16 and f["examples"]==128
                files[f["file"]]=f["sha"]
    assert len(files)==36 and packed["files"]==files
    return packed


def main(hashes=True):
    assert __debug__
    n=check_files(R,SRC) if hashes else 0
    lock=pinned("frozen.json",R,SRC)
    verify_sources()
    config=read(TOP/"docs/train4.json")
    p=result(R,"profile","profileFT_201")
    assert p["setting"]==config["setting"]==dict(batch=16,graph=True)
    chosen=max((q for q in p["trials"] if q["law"]=="H"),key=lambda q:q[q["selected"]]["rate"])
    assert chosen["batch"]==16 and all(z["graph"]["mean_loss_relative_difference"]<.03 for z in p["trials"])
    for failed in ("interface","interface-r1"):
        q=read(R/failed/"queue.json")
        assert q["jobs"][0]["error"]=="KeyError" and any(q["codes"].values())
    v=result(R,"interface-r2","checkFT_201")
    assert v["status"]=="PASS" and v["exact"] and v["paired_test"]["same"]
    for law in ("H","C"):
        for q in v["models"][law]:
            assert q["zero_after_cut"] and q["blocked_future"] and q["ledger_disagreements"]>0 and q["v_gap"]>0
            assert q["first_step_equal"] and all(t["velocity"]>0 and t["force"]>0 for t in q["signals"].values())
    schemes=(("screen",("C","H"),range(201,205)),("fit",("C",),range(101,117)),
             ("ablate",("Cnow","Cself"),range(101,109)))
    starts={}
    dev={}
    for phase,types,seeds in schemes:
        check_queue(R,phase,len(types)*len(seeds))
        assert check_queue(R,phase+"-eval",len(types)*len(seeds))["finished"]<lock["at"]
        for kind in types:
            vals=[]
            for seed in seeds:
                fit=result(R,phase,f"train{kind}_{seed}")
                assert fit["epochs"]==16 and fit["batch"]==16 and fit["graph"] and fit["updates"]==4096
                assert fit["model"]==kind and fit["n"]==4096 and fit["n_dev"]==512
                assert fit["parameters"]==43060 and fit["work_units"]==65536
                assert min(fit["curve"],key=lambda q:q["dev"])["epoch"]==fit["best_epoch"]
                assert starts.setdefault(seed,fit["init_sha"])==fit["init_sha"]
                name=f"{phase}-eval/validate{kind}_{seed}.json"
                q=read(R/name)["result"]
                assert sha(R/name)==lock["policies"][name]
                assert q["weights"]==fit["weights"]==lock["weights"][f"{phase}_{kind}_{seed}.pt"]
                policy(q)
                vals.append(q["objective"])
            if phase=="screen":
                dev[kind]=mean(vals)
    assert lock["screens"]==dev and lock["champion"]==min(dev,key=dev.get)=="C"
    assert len(set(lock["weights"].values()))==len(lock["weights"])==40
    assert len(table(R,"dev"))==160 and len(table(R,"calibration"))==560
    use=audit_leases(R)
    assert use["nonzero"]==2
    print("PASS FT1",n,"files, 40 Transformer runs, 560 calibration pairs, closed-loop selection",dev,round(use["gpu_hours"],5),"GPU h")


if __name__=="__main__":
    main()
