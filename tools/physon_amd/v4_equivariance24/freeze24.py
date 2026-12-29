"""Immutable primary panel manifest. Model and data hashes are checked before each run."""
import sys,datetime as dt
from env24 import ROOT,SRC,SEEDS,sha,read,write,runtime

PARENT="a06a091eee188d0a2f4868df9ef6afbedfd9df2eaa3f1d7fa32d9c9b44f73707"


def proof(tag):
    d=ROOT/"records"/tag
    end=read(d/"done.json")
    assert end["ok"] and len(end["completed"])==end["tasks"]
    return [read(d/f"ok-{j:04d}.json") for j in end["completed"]]


def build():
    from study24 import settings,PLAN
    assert not (ROOT/"products/confirmation").exists()
    trained=proof("fit_set")
    weights={}
    for r in trained:
        v=r["result"]
        path=ROOT/"private"/v["file"]
        assert sha(path)==v["sha"]
        weights[path.name]=v["sha"]
    assert len(weights)==16
    controls=proof("contract01")
    assert len(controls)==12
    for row in controls:
        a=row["result"]
        if "maximum" in a:
            m=a["maximum"]
            assert m["first"]==m["resume_first"]==0 and m["x"]<=1.e-5 and m["force"]<=1.e-4
            assert a["variations"]["set"]["mass"]<=2.e-6 and a["variations"]["set"]["hard"]==0
        else:
            assert a["metrics"]["physical"]["struck"]>0 and a["metrics"]["physical"]["discrepancy"]<=1.e-5
    runs={k:read(ROOT/"records"/k/"plan.json")["version"] for k in ("learn_data","bench_train","fit_set","calibration","contract01")}
    return dict(schema="ft24-primary",source=sha(SRC/"manifest.json"),files=read(SRC/"manifest.json"),
       predecessor=PARENT,training=sha(ROOT/"data/training.json"),programs=runs,seeds=list(SEEDS),weights=weights,
       policy=settings("calibration"),plan=PLAN,stage="confirmation",batch=32,protocol=sha(SRC/"FT24-protocol.md"),
       time=dt.datetime.now(dt.timezone.utc).isoformat(),resampling=[50000,.975,6242601])


if __name__=="__main__":
    runtime(101,"cpu")
    out=ROOT/"private/primary.json"
    write(out,build())
    print("LOCK",sha(out),read(out)["policy"])
