"""Second implementation of the locked primary comparisons and file provenance checks."""
import csv, gzip, json, hashlib, sys, statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
LINE="b4"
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
    import itertools
    signs={}
    for split,n in (("test",256),("place",128)):
        # Direct permutation replay (rather than the main subset weights).
        for score in ("vel","ke"):
            cells=np.stack([array(rows,n,score,rep=2,method=f"d{i:02}",split=split) for i in range(16)])
            effect=np.zeros((4,n,8))
            for trial in itertools.permutations(range(4)):
                i=0
                for a in trial:
                    j=i+(1<<a)
                    effect[a]+=cells[i]-cells[j]
                    i=j
            effect/=24.
            assert np.allclose(effect.sum(0),cells[0]-cells[15],rtol=1.e-9,atol=1.e-12)
            lookup=p["panels"][split]["all"]["effects"][score]
            for j,t in enumerate("TNPK"):
                ci=lookup["contributors"][t]
                match(float(effect[j].mean()/cells[0].mean()),ci["fraction"])
                if score=="vel" and split=="test":
                    cross_check(effect[j],ci,settings["rng"],.9875)
                    signs[t]=bool(ci["fraction"]>=.05 and ci["corrected_lo"]>0 and (effect[j].sum(0)>0).sum()>=6)
            match(float((cells[8]-cells[15]-cells[0]+cells[7]).mean()),lookup["interaction"]["delta"])
    assert signs==p["checks"] and bool(any(signs.values()))==p["accepted"]
    for r in rows:
        if r["arm"]=="ft2":continue
        i=int(r["arm"][1:])
        if i&1:assert float(r["time_abs"])==0
        if i&2:assert float(r["fn"])==0
        if i&4:assert float(r["fp"])==0
        matchvals=sum(float(r[k]) for k in ("internal","drive","drag","damping"))
        assert abs(matchvals-float(r["dK"]))<2.e-6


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
