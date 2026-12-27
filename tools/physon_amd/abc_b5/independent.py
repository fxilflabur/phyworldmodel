"""Second implementation of the locked primary comparisons and file provenance checks."""
import csv, gzip, json, hashlib, sys, statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
LINE="b5"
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
    def data(method,key):return array(rows,256,key,rep=2,method=method,split="test")
    s=p["panels"]["test"]["all"]
    q=s["effects"]["guard"]
    checks={}
    for k in ("vel","fn","ghost"):
        x,y=data("guard",k),data("b3",k)
        cross_check(x-y,q[k],settings["rng"],.975)
        match(x.mean()/y.mean()-1,q[k]["relative"])
        if k!="vel":checks[k]=q[k]["corrected_hi"]<0 and q[k]["lower_seeds"]>=6 and q[k]["relative"]<=-.03
    def ratio(k):return float(data("guard",k).mean()/data("b3",k).mean())
    def support(mode):return float(data(mode,"lost").sum()/data(mode,"support").sum())
    def f1(a):
        t,v,u=[data(a,k).sum(0) for k in ("tp","fp","fn")]
        return float(np.mean(2*t/(2*t+u+v)))
    checks.update(speed=ratio("vel")<=1.,impulse=ratio("internal_impulse")<=1.,energy=ratio("ke")<=1.02,
                  support=support("guard")-support("b3")<=.005,spurious=ratio("fp")<=1.1,event=f1("guard")>=f1("b3"),
                  low=not array(rows,64,"fp",rep=2,method="guard",split="low").any())
    assert p["checks"]==checks and all(checks.values())==p["accepted"]
    for r in rows:
        assert float(r["commits"])<=settings["cap"]*32
        assert abs(sum(float(r[k]) for k in ("internal","drive","drag","damping"))-float(r["dK"]))<2.e-6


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
        origin=0 if rep==1 else (int(r["variant"]) if "variant" in r else int(r["origin"]=="32"))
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
        phase="fit"
        record=read(R/("b-"+phase)/(phase+"_"+str(s)+".json"))
        assert record["result"]["weights"][name]==v
        assert record["job"]==phase+"_"+str(s)
    check(p,ref["settings"],raw("confirm"))


def main():
    assert __debug__
    f=BASE/"decision.json"
    checkpoint(read(f))
    print("PASS",LINE,"independent primary decision and paired direct-index sample",hashlib.sha256(f.read_bytes()).hexdigest())


if __name__=="__main__":main()
