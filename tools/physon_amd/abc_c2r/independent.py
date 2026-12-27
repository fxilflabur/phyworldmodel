"""Second implementation of the locked primary comparisons and file provenance checks."""
import csv, gzip, json, hashlib, sys, statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
LINE="c2r"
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
    main=LINE=="c2"
    arm="sensor" if main else "norm"
    selected=settings["chosen"]
    if main:
        calibration=raw("cal")
        def score(k):
            grp=[r for r in calibration if r["arm"]==k]
            return statistics.fmean(float(r["life"]) for r in grp),statistics.fmean(float(r["force"]) for r in grp),k
        assert selected==min(("legacy","peak","elastic","cubic","variation"),key=score)
    for group in (("width","both") if main else ("test","place")):
        y=array(rows,256,"life",rep=1,method=arm,split=group)
        x=array(rows,256,"life",rep=1,method=selected,split=group,prior=selected in ("variation","elastic","cubic"))
        v=p["panels"][group]["main"]
        cross_check(y-x,v,settings["rng"],.975)
        match(float(y.mean()/x.mean()-1),v["relative"])
        if not main:
            z=array(rows,256,"life",rep=1,method="variation",split=group,prior=True)
            cross_check(y-z,p["panels"][group]["controls"]["variation"],settings["rng"]+1,.975)
    for r in rows:
        assert 0<=float(r["life"])<=1 and 0<=float(r["brier"])<=1
        assert float(r["local_score"])<=float(r["local_n"])


def raw(tag):
    data=[]
    for p in sorted((R/"tables").glob(tag+"_*.csv.gz")):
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
        phase=LINE[0]+"-fitdev" if s<=102 else LINE[0]+"-fit"
        record=read(R/phase/("fit_"+str(s)+".json"))
        assert record["result"]["weights"][name]==v
        assert record["job"]=="fit_"+str(s)
    check(p,ref["settings"],raw("confirm"))


def main():
    assert __debug__
    f=BASE/"decision.json"
    checkpoint(read(f))
    print("PASS",LINE,"independent primary decision and paired direct-index sample",hashlib.sha256(f.read_bytes()).hexdigest())


if __name__=="__main__":main()
