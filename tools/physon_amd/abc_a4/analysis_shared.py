"""No trajectory, torch or GPU dependencies. Cohorts use source x seed pairing."""
import csv, gzip, hashlib, json, math
from pathlib import Path
import numpy as np

def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def details(path,phase):
    q=load(path/phase/"queue.json")
    assert q["finished"]>q["registered"] and q["jobs"] and all(v==0 for v in q["codes"].values())
    for x in q["jobs"]:
        assert x["status"]=="done"
        record=load(path/phase/(x["name"]+".json"))
        assert x["slot"]==record["slot"] and x["worker"]==record["worker"]
        yield record["result"]


def records(path,phase):
    for job in details(path,phase):
        f=path/"tables"/job["table"]
        assert digest(f)==job["sha"]
        with gzip.open(f,"rt",encoding="utf-8") as stream:
            n=0
            for row in csv.DictReader(stream):
                n+=1
                yield row
            assert n==job["rows"]


def grid(rows,key,n,rep=1):
    total=np.zeros((n,8))
    count=np.zeros((n,8),np.int32)
    for r in rows:
        i=int(r["case"])
        j=int(r["seed"])-101
        assert 0<=i<n and 0<=j<8
        total[i,j]+=float(r[key])
        count[i,j]+=1
    assert (count==rep).all() and np.isfinite(total).all(),(key,rep,count.min(),count.max())
    return total/rep


def crossed(x,corr=1,seed=1234,denom=None):
    # Independent resampling of sources and model seeds. Retain pairing across methods.
    assert x.shape[1]==8 and np.isfinite(x).all()
    n,s=x.shape
    g=np.random.default_rng(seed)
    draws=[]
    for _ in range(100):
        rows=g.integers(0,n,size=(500,n))
        wt=np.bincount((rows+n*np.arange(500)[:,None]).ravel(),minlength=500*n).reshape(500,n)
        j=g.integers(0,s,size=(500,s))
        batch=np.arange(500)[:,None]
        delta=(wt@x)[batch,j].sum(1)
        count=n*s if denom is None else (wt@denom)[batch,j].sum(1)
        assert np.all(count>0)
        draws.append(delta/count)
    q=.025/corr
    low,high,main_low,main_high=np.quantile(np.concatenate(draws),[.025,.975,q,1.-q])
    return dict(delta=float(x.mean() if denom is None else x.sum()/denom.sum()),
                lo=float(low),hi=float(high),level=100-5/corr,
                corrected_lo=float(main_low),corrected_hi=float(main_high),
                lower_seeds=int((x.sum(0)<0).sum()),higher_seeds=int((x.sum(0)>0).sum()),
                lower_cases=int((x.sum(1)<0).sum()),higher_cases=int((x.sum(1)>0).sum()))


def events(rows):
    seed=np.zeros((8,3))
    for r in rows:
        seed[int(r["seed"])-101]+=np.array([float(r[z]) for z in ("tp","fp","fn")])
    t,f,n=seed.T
    out={key:int(v.sum()) for key,v in zip(("tp","fp","fn"),seed.T)}
    for key,a,b in (("f1",2*t,2*t+f+n),("precision",t,t+f),("recall",t,t+n)):
        out[key]=float((a/b).mean()) if (b>0).all() else None
    return out


def stats(rows,n,rep=1,extras=()):
    out=events(rows)
    for k in ("pos","vel","mean_pos","mean_vel","ke","signed_ke",*extras):
        a=grid(rows,k,n,rep)
        m=a.mean(1)
        out[k]=float(m.mean())
        out[k+"_p95"]=float(np.quantile(m,.95))
        out[k+"_worst"]=float(m.max())
        out[k+"_id"]=int(m.argmax())
    return out


def rel(a,b,k):
    return a[k]/b[k]-1.
