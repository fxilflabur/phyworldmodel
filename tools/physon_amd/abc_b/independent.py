"""Second implementation of the locked primary comparisons and file provenance checks."""
import csv, gzip, json, hashlib, sys, statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
LINE="b"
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


def bcheck(d,h):
    grid=np.full((2,256,8,2),np.nan)
    for row in confirm():
        if row["split"]!="test" or row["arm"] not in ("auto","causal"):continue
        coord=(int(row["arm"]=="causal"),int(row["case"]),int(row["seed"])-101,int(row["origin"]=="32"))
        grid[coord]=float(row["vel"])
    assert np.isfinite(grid).all()
    x=(grid[1]-grid[0]).mean(2)
    cross_check(x,d["details"]["all"]["compare"],h["rng"],.95)
    # Independent audit of the finite pre-test calibration choice.
    rows=list(confirm("cal"))
    for t in ("19","32"):
        data={}
        for name in {r["arm"] for r in rows}:
            points=[]
            for s in (101,102):
                cells=[r for r in rows if r["origin"]==t and int(r["seed"])==s and r["arm"]==name]
                assert len(cells)==64
                p,v,k,tp,fp,fn=[statistics.fmean(float(r[z]) for r in cells) for z in ("pos","vel","ke","tp","fp","fn")]
                points.append([p,v,k,2*tp/(2*tp+fp+fn)])
            data[name]=np.mean(points,0)
        ref=data.pop("auto")
        rank=[(sum([p>1.02*ref[0],ke>ref[2],f1<ref[3]-.01]),v,key) for key,(p,v,ke,f1) in data.items()]
        assert min(rank)[2]==h["chosen"][t]
    from report import analyze
    for name,raw in analyze(R).items():
        with (BASE.parent/"abc_b_audit"/(name+".csv")).open(encoding="utf-8") as f:published=list(csv.DictReader(f))
        assert len(published)==len(raw)
        for a,b in zip(published,raw):
            for key,v in b.items():
                if isinstance(v,str):assert a[key]==v
                else:match(float(a[key]),v)


def main():
    assert __debug__
    cfg=read(R/"lock.json")["settings"]
    d=read(BASE/"decision.json")
    bcheck(d,cfg)
    print("PASS",LINE,"direct-index bootstrap, 50000 draws, primary selection and pairing")
    print("decision SHA256",hashlib.sha256((BASE/"decision.json").read_bytes()).hexdigest())


if __name__=="__main__":main()
