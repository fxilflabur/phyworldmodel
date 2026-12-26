"""Post-hoc sensitivity to resampling BOTH initialization seeds and source cases.

This deliberately does not modify any pre-specified acceptance decision.
The five seeds are shared across all panels included in a given contrast.
"""
from pathlib import Path
from collections import defaultdict
import io
import csv
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]/"results/amd_v03_p33b"
OUT=ROOT/"sensitivity"
DRAWS=50000
SEED=2026123351


def compute(blocks):
    # Repeated blocks remain distinct. Preserve each panel's valid case count.
    rng=np.random.default_rng(SEED)
    valid_count=sum(len(b) for b in blocks)
    point=np.concatenate(blocks).mean(0)
    samples=[]
    for _ in range(DRAWS//500):
        seeds=rng.integers(0,5,(500,5))
        summed=np.zeros((500,5),dtype=float)
        for v in blocks:
            n=len(v)
            ix=rng.integers(0,n,(500,n))
            # Explicit row offsets avoid treating bootstrap draws as independent data.
            ids=ix+np.arange(500)[:,None]*n
            w=np.bincount(ids.ravel(),minlength=500*n).reshape(500,n)
            summed+=w@v
        samples.append(np.take_along_axis(summed,seeds,axis=1).mean(1)/valid_count)
    draws=np.concatenate(samples)
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(n=valid_count,mean=point.mean(),lo=lo,hi=hi,negative_seeds=int(np.count_nonzero(point<0)),
                **{f"seed{s+42}":v for s,v in enumerate(point)})


def rows(p):
    with p.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def calculate():
    items=defaultdict(lambda:defaultdict(list))
    for file in ("main","other"):
        for z in rows(OUT/(file+".csv")):
            items[(z["arm"],z["contrast"])][z["stage"]].append(z)
    report=[]
    for (arm,tag),panel in items.items():
        for metric in ("p16","end","vel"):
            blocks=[]
            for stage,data in panel.items():
                assert [int(z["family"]) for z in data]==list(range(512 if stage=="33b" else 256))
                pts=np.array([[float(z[metric+str(k)]) for k in range(42,47)] for z in data
                              if metric!="p16" or int(z["valid16"])],dtype=float)
                assert np.isfinite(pts).all()
                blocks.append(pts)
            report.append(dict(arm=arm,contrast=tag,panel="+".join(panel),metric=metric,
                               draws=DRAWS,rng=SEED,**compute(blocks)))
    return report


def audit(report):
    baseline=rows(ROOT/"replications/effects.csv")
    parent=ROOT.parent
    for v in report:
        tag=v["contrast"]
        arm=v["arm"]
        h="after16" if v["metric"]=="p16" else "end"
        k="vel" if v["metric"]=="vel" else "pos"
        if tag=="commit":
            r=next(t for t in baseline if t["arm"]==arm and t["h"]==h and t["scope"]=="available")
            expected=float(r["delta"]) if k=="pos" else float(r["velocity_write"])-float(r["velocity_record"])
        else:
            a,b={"hybrid19":("hybrid","write"),"hybrid32":("hybrid","write"),"policy":("policy","write"),
                 "neighbor":("A2","A1"),"attention":("A2","Mean"),"coarse":("A4","A3"),"fixed":("A3","A0"),
                 "quota":("risk256","A0"),"scheduler":("gain256","risk256"),"full_budget":("risk3026","A0")}[tag]
            tests=rows(parent/("amd_v03_p"+v["panel"])/"tables/paired.csv")
            t=next(z for z in tests if z["left"]==a and z["right"]==b and z["h"]==h and z["metric"]==k and
                   z.get("arm","D")==arm and int(z.get("origin",19))==(32 if tag=="hybrid32" else 19))
            expected=float(t["mean"] if "mean" in t else t["delta"])
        np.testing.assert_allclose(v["mean"],expected,atol=1.e-11)


def main(check=False):
    results=calculate()
    audit(results)
    f=io.StringIO(newline="")
    w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
    path=OUT/"crossed.csv"
    if check:
        # Last-bit arithmetic can differ across NumPy/BLAS implementations.
        cached=rows(path)
        assert len(cached)==len(results)
        for a,b in zip(cached,results):
            for k,v in b.items():
                if isinstance(v,str):
                    assert a[k]==v
                else:
                    np.testing.assert_allclose(float(a[k]),v,atol=1.e-12)
    else:
        with path.open("xb") as stream:
            stream.write(f.getvalue().encode("utf8"))
    print("PASS",len(results),"sensitivity comparisons, 50000 crossed bootstrap draws")


if __name__=="__main__":
    main("--check" in sys.argv)
