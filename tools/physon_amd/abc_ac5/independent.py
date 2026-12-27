"""Second implementation of the locked primary comparisons and file provenance checks."""
import csv, gzip, json, hashlib, sys, statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
LINE="ac5"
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
    method=settings["selected"]
    gates=[]
    for panel in ("test","both"):
        score=p["panels"][panel];n=settings["panels"][panel]
        def data(arm,key="total"):return array(rows,n,key,rep=2,method=arm,split=panel)
        x=data(method);best=data(method,"best")
        for compare in settings["controls"]:
            y=data(compare)
            d=score["contrasts"][compare]
            cross_check(x-y,d,settings["rng"],.9875)
            match(float(x.mean()/y.mean()-1.),d["relative"])
            match(float((y.mean()-x.mean())/(y.mean()-best.mean())),d["share"])
            gates.append(d["corrected_hi"]<0 and d["lower_seeds"]>=6 and d["share"]>=.05)
    assert all(gates)==p["accepted"]
    # Raw, direct grouping of six held-out procedures, without loading world tensors.
    bins={}
    for f in sorted((R/"tables").glob("world_confirm_*.csv.gz")):
        for r in source(f):
            if r["split"] not in ("test","both") or r["arm"] not in ("point","prior","swap") or r["action"] not in ("oblique","shear"):continue
            key=(r["split"],r["arm"])
            q=bins.setdefault(key,np.zeros((settings["panels"][key[0]],8,2)))
            i=int(r["case"]);j=int(r["seed"])-101
            q[i,j]+=[float(r["x"]),1.]
    transfer=[]
    for panel in ("test","both"):
        def world(tag):
            z=bins[panel,tag]
            assert (z[:,:,1]==4).all()
            return z[:,:,0]/4
        for k in ("prior","swap"):
            v=p["panels"][panel]["physics"]["tests"]["unseen_"+k]
            cross_check(world("point")-world(k),v,settings["rng"],.9875)
            transfer.append(v["corrected_hi"]<0 and v["lower_seeds"]>=6)
    assert all(transfer)==p["transfer_pass"]
    for r in rows:
        assert abs(float(r["total"])-sum(float(r[k]) for k in ("track","side","damage")))<2.e-6
        if r["arm"]!="random":assert len(r["actions"].split("."))==20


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
