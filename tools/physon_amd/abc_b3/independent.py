"""Second implementation of the locked primary comparisons and file provenance checks."""
import csv, gzip, json, hashlib, sys, statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
LINE="b3"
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
    # Post-hoc direction/size diagnostics, distinct from the primary gate.
    def raw_values(name,key):
        return array(rows,256,key,rep=2,method=name,split="test").mean(1)
    def ratio(key):return raw_values("split",key)/raw_values("ft2",key)-1
    speed,energy=ratio("vel"),ratio("ke")
    for bound in (0.,.02):
        print("post-hoc minimum change",bound,"speed better and energy worse",
              int(((speed < -bound)&(energy>bound)).sum()),"both better",
              int(((speed < -bound)&(energy < -bound)).sum()))
    print("sampled force improves, integrated impulse worsens",int(((ratio("force")<0)&(ratio("internal_impulse")>0)).sum()))
    for origin in ("all","19","32"):
        selected=[r for r in rows if r["split"]=="test" and (origin=="all" or r["origin"]==origin)]
        def mat(arm):
            q=np.zeros((256,8))
            for r in selected:
                if r["arm"]==arm:q[int(r["case"]),int(r["seed"])-101]+=float(r["vel"])
            return q/(2 if origin=="all" else 1)
        y=mat("split")
        for arm in ("ft2","k","e","tied"):
            v=p["panels"]["test"][origin]["contrasts"][arm]
            base=mat(arm)
            cross_check(y-base,v,settings["rng"],.95 if arm=="ft2" else 1.-.05/3)
            match(float(y.mean()/base.mean()-1.),v["vel"])
    for r in rows:
        predicted=sum(float(r[k]) for k in ("internal","drive","drag","damping"))
        assert abs(predicted-float(r["dK"]))<2e-6
        assert abs(float(r["internal"])+float(r["dU_geom"])-float(r["discrete"]))<2e-6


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
