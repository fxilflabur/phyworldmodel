"""Second implementation of the locked primary comparisons and file provenance checks."""
import csv, gzip, json, hashlib, sys, statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
LINE="c"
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


def confirm(name="confirm",suffix=""):
    files=sorted((R/"tables").glob(name+"_*"+suffix+".csv.gz"))
    for f in files:
        if suffix=="" and f.name.endswith("_fork.csv.gz"):continue
        yield from source(f)


def ccheck(d,h):
    grid=np.full((2,256,8,2,2),np.nan)
    for row in confirm():
        if row["split"]!="test" or row["arm"] not in (h["chosen"],"accum") or row["law"] not in ("fatigue","both"):continue
        a,b,x,y=map(float,(row["one_first"],row["six_first"],row["pred1"],row["pred6"]))
        correct=.5 if x==y else float((x>y)==(a>b))
        coord=(int(row["arm"]=="accum"),int(row["case"]),int(row["seed"])-101,int(row["law"]=="both"))
        grid[coord]=[correct*float(a!=b),float(a!=b)]
    assert np.isfinite(grid).all()
    assert np.array_equal(grid[0,:,:,:,1],grid[1,:,:,:,1])
    cross_check((grid[1,:,:,:,0]-grid[0,:,:,:,0]).mean(2),d["main"],h["rng"],.95,grid[0,:,:,:,1].mean(2))


def main():
    assert __debug__
    cfg=read(R/"lock.json")["settings"]
    d=read(BASE/"decision.json")
    ccheck(d,cfg)
    print("PASS",LINE,"direct-index bootstrap, 50000 draws, primary selection and pairing")
    print("decision SHA256",hashlib.sha256((BASE/"decision.json").read_bytes()).hexdigest())


if __name__=="__main__":main()
