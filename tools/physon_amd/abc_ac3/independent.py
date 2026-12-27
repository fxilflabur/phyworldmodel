"""Second implementation of the locked primary comparisons and file provenance checks."""
import csv, gzip, json, hashlib, sys, statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
LINE="ac3"
BASE=ROOT/"results"/("abc_"+LINE)
R=BASE/"records"


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def source(q):
    with gzip.open(q,mode="rt",encoding="utf-8") as f:
        yield from csv.DictReader(f)


def sample(data,rng,level,den=None):
    # Use raw indexing followed by a sample mean. Does not use the main counting implementation.
    z=np.random.default_rng(rng)
    samples=[]
    n,k=data.shape
    for _ in range(100):
        rows=z.integers(0,n,(500,n))
        cols=z.integers(0,k,(500,k))
        val=data[rows[:,:,None],cols[:,None,:]].mean((1,2))
        if den is not None:
            val=val/den[rows[:,:,None],cols[:,None,:]].mean((1,2))
        samples.extend(val.tolist())
    prob=(1.-level)/2.
    return np.quantile(samples,[prob,1.-prob])


def match(a,b):
    if a is None or b is None:
        assert a is b
    else:
        assert abs(a-b)<2.e-10,(a,b)


def cross_check(x,decision,seed,level,den=None):
    a,b=sample(x,seed,level,den)
    match(a,decision["corrected_lo"])
    match(b,decision["corrected_hi"])
    match(float(x.mean()/(1. if den is None else den.mean())),decision["delta"])
    assert int((x.mean(0)<0).sum())==decision["lower_seeds"]
    assert int((x.mean(0)>0).sum())==decision["higher_seeds"]


def check(p,settings,rows):
    joint=LINE=="ac3"
    ctrl=settings["control"]
    target="total" if joint else "error"
    assert settings["primary"]==target
    controls=["random","fixed","pre"]+(["per_goal"] if joint else [])
    assert ctrl==min(controls,key=settings["calibration"].get)
    for r in rows:
        assert abs(float(r["error"])-.5*(float(r["k"])+float(r["critical"])))<2.e-6
        if joint:
            assert abs(float(r["total"])-sum(float(r[x]) for x in ("track","frac","probe")))<2.e-6
            assert abs(float(r["regret"])-float(r["total"])+float(r["global"]))<2.e-6
    passed=all(float(r["broken"])==0 for r in rows)
    for split in ("test","both"):
        n=settings["panels"][split]
        panel=p["panels"][split]
        mats={k:array(rows,n,target,rep=1,method=k,split=split) for k in settings["methods"]}
        for role,name in (("main",ctrl),("none","none"),("feedback","pre")):
            level=(.9875 if joint else .975) if role=="main" or (joint and role=="none") else .95
            x,y=mats["active"],mats[name]
            v=panel[role]
            cross_check(x-y,v,settings["rng"],level)
            match(float(x.mean()/y.mean()-1),v["change"])
            if role=="main" or (joint and role=="none"):
                passed=passed and v["change"]<=-.05 and v["corrected_hi"]<0 and v["lower_seeds"]>=6
        def chosen(k):
            return {(r["case"],r["seed"]):[int(x) for x in r["order"].split(".")] for r in rows
                    if r["split"]==split and r["arm"]==k}
        a,b=chosen("active"),chosen("pre")
        assert a==chosen("silent")==chosen("wrong")
        assert all((x-7)//5==(y-7)//5 for key in a for x,y in zip(a[key],b[key]))
    assert bool(passed)==p["accepted"]


def raw(tag):
    data=[]
    for p in sorted((R/"tables").glob(tag+"*.csv.gz")):
        data.extend(source(p))
    return data


def array(rows,n,key,*,rep,method,split,prior=False,bg=None):
    z=np.full((n,1 if prior else 8,rep),np.nan)
    for r in rows:
        if r["arm"]!=method or r["split"]!=split or bg and bg!=r["bg"]:continue
        seed=0 if prior else int(r["seed"])-101
        origin=0 if rep==1 else int(r["origin"]=="32")
        ix=(int(r["case"]),seed,origin)
        assert np.isnan(z[ix]),ix
        z[ix]=float(r[key])
    assert np.isfinite(z).all()
    return z.mean(2)


def checkpoint(p):
    ref=read(R/"lock.json")
    assert ref["settings"]["panels"] and ref["settings"]["bootstrap"]==50000
    assert ref["program"]["src/decision.py"]==hashlib.sha256((Path(__file__).parent/"decision.py").read_bytes()).hexdigest()
    for name,v in ref["weights"].items():
        s=int(name.split("_")[-1].split(".")[0])
        phase="policy" if name.startswith(("probe_","goal_")) else "fit"
        record=read(R/("j-"+phase)/(phase+"_"+str(s)+".json"))
        assert record["result"]["weights"][name]==v
        assert record["job"]==phase+"_"+str(s)
    check(p,ref["settings"],raw("confirm"))


def main():
    assert __debug__
    f=BASE/"decision.json"
    checkpoint(read(f))
    print("PASS",LINE,"independent primary decision and paired direct-index sample",hashlib.sha256(f.read_bytes()).hexdigest())


if __name__=="__main__":main()
