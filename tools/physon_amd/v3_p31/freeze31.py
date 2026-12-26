"""Explicit phase boundaries. No GPU work or test-data access during selection."""
import sys
from datetime import datetime,timezone
from pathlib import Path
import os
from statistics import mean
from common import W,S,SEEDS,read_json,save_json,digest

P=W/"protocol"
R=W/"records"
BASE=("AP","F","R","D","G")
TRAIN=("F","R","D","G","T")
MATRIX=read_json(P/"P3-first-matrix.json")
PROPOSAL=MATRIX["proposed_T_promotion"]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def persist(name,doc):
    path=R/(name+".json")
    assert not path.exists(),path
    save_json(path,dict(at=stamp(),**doc))
    print(name,doc.get("status"),flush=True)


def clean(phase):
    q=read_json(R/phase/"queue.json")
    assert not any(q["codes"].values()),q["codes"]
    assert all(j["status"]=="done" for j in q["jobs"])
    assert all(r["code"]==0 for r in q["leases"] if r["kind"]=="release")
    return q


def record(phase,arm,seed):
    return read_json(R/phase/f"{arm}_{seed}.json")["result"]


def recipe():
    prep=read_json(R/"preflight.json")
    assert prep["corrupt_future_raw"]==24 and prep["artifacts"]==[55,15]
    clean("interfaces-r1")
    rc=record("interfaces-r1","wiring",42)
    assert rc["status"]=="PASS" and len(rc["controls"])==25
    for k,data in rc["controls"].items():
        assert data["bypass"]==data["future"]==data["aux"]==0.
        assert min(data["readout_delta"],data["action_delta"])>0
    checks={}
    for phase in sys.argv[2:] or ["bench"]:
        q=read_json(R/phase/"queue.json")
        for job in q["jobs"]:
            if job["status"]=="done":
                a=job["arm"][5:]
                assert a in TRAIN
                j=record(phase,job["arm"],42)
                checks[a]=dict(**j["selected"],phase=phase,sample_id_sha256=j["sample_id_sha256"])
    assert set(checks)==set(TRAIN)
    assert len(set(v["sample_id_sha256"] for v in checks.values()))==1
    assert all(608%v["micro"]==0 for v in checks.values())
    clean("kernel")
    ker=record("kernel","benchKernel",42)["selected"]
    checks["T"].update(ker)
    for d in (R,P):
        assert not (d/"attention.json").exists()
        save_json(d/"attention.json",ker)
    result=dict(arms=checks,at=stamp(),declared="P3.0",status="PASS",gpu_tests=len(rc["controls"]))
    assert not (P/"recipe.json").exists()
    save_json(P/"recipe.json",result)
    save_json(R/"recipe.json",result)
    print(result,flush=True)


def pilot():
    q=clean("pilot")
    assert len(q["jobs"])==5
    validation={}
    for arm in TRAIN:
        v=record("pilot","pilot"+arm,42)
        assert v["pilot"] and v["epochs"]==2 and v["origins_per_epoch"]==1920 and v["updates"]==8
        assert all(0<=x<1.e3 for x in v["dev"])
        validation[arm]=dict(wall_s=v["wall_s"],rate=v["rate"],params=v["params"])
    size=[v["params"] for v in validation.values()]
    assert max(size)/min(size)<=1.05
    persist("pilotpass",dict(status="PASS",pilot=validation))
    print(validation)


def choose():
    assert read_json(R/"pilotpass.json")["status"]=="PASS"
    clean("fit")
    scores={}
    ordered={}
    for arm in BASE+("T",):
        values=[]
        for seed in SEEDS:
            row=record("fit","fit"+arm,seed)
            assert row["arm"]==arm and row["seed"]==seed
            if arm!="AP":
                assert row["updates"]==1440 and row["train_windows"]==608*30*48
                assert row["weights_sha"]==digest(S/f"models/{arm}_{seed}.pt")
                assert min(row["validation"],key=lambda z:z["dev"][-1])["epoch"]==row["selected_epoch"]
                assert row["order_hash"]==ordered.setdefault(seed,row["order_hash"])
            values.append(row["dev"][-1])
        scores[arm]=mean(values)
    best=min(BASE,key=lambda a:scores[a])
    ratio=scores["T"]/scores[best]
    result=dict(status="NON_T_FROZEN",dev_mean_h16=scores,competitor=best,ratio_T=ratio,
                diagnostic_Tnow=ratio<=1.02,orders=ordered,fit_queue=digest(R/"fit/queue.json"))
    persist("choice",result)
    print(result)


def lock():
    choice=read_json(R/"choice.json")
    assert digest(R/"fit/queue.json")==choice["fit_queue"]
    names=BASE+("T",)
    if choice["diagnostic_Tnow"]:
        clean("now")
        names+=("Tnow",)
    hashes={}
    for arm in names:
        for seed in SEEDS:
            row=record("now" if arm=="Tnow" else "fit","fit"+arm,seed)
            saved=Path(os.environ["Q"]) if arm=="AP" else S
            f=f"{arm}_{seed}.pt"
            hashes[f]=digest(saved/"models"/f)
            assert hashes[f]==row["model_hash" if arm=="AP" else "weights_sha"]
            if arm=="Tnow":
                assert row["order_hash"]==choice["orders"][str(seed)] and row["updates"]==1440
    files=sorted((W/"src").glob("*.py"))+sorted((W/"protocol").glob("*"))
    code={str(f.relative_to(W)):digest(f) for f in files if f.is_file()}
    for f in ("eval31.py","panel31.py","analyze31.py","model31.py","fit31.py","fork31.py"):
        assert "src/"+f in code
    assert not (S/"data/blind.pt").exists()
    persist("lock",dict(status="LOCKED_PRE_GENERATION",competitor=choice["competitor"],arms=names,
              weights=hashes,programs=code,choice_sha=digest(R/"choice.json"),gates=PROPOSAL))
    print("LOCKED",len(hashes),choice["competitor"])


def check_lock():
    z=read_json(R/"lock.json")
    for name,h in z["programs"].items():
        assert digest(W/name)==h,name
    assert digest(R/"choice.json")==z["choice_sha"]
    return z


if __name__=="__main__":
    {"recipe":recipe,"pilot":pilot,"choose":choose,"lock":lock,"check":check_lock}[sys.argv[1]]()
