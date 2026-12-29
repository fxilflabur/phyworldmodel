"""Seal the independent revision after calibrating only with non-test probe responses."""
import datetime as dt
import tasks24
from env24 import ROOT,SRC,SEEDS,read,write,runtime,sha

def receipts(name):
    path=ROOT/"records"/name
    state=read(path/"done.json")
    assert state["ok"]
    return [read(path/f"ok-{i:04d}.json") for i in state["completed"]]


def freeze(tag,contracts,trains):
    runtime(101,"cpu")
    from test_r24 import PLAN,policy
    cfg=policy(tag)
    cfg["set"]=read(ROOT/"private/primary.json")["policy"]["set"]
    files={}
    for train in trains:
        for item in receipts(train):
            r=item["result"]
            assert r["sha"]==sha(ROOT/"private"/r["file"])
            files[r["file"]]=r["sha"]
    assert len(files)==16
    for item in receipts(contracts):
        v=item["result"]
        if "maximum" in v:
            assert v["maximum"]["first"]==v["maximum"]["resume_first"]==0
            assert v["maximum"]["x"]<=1.e-5 and v["maximum"]["force"]<=1.e-4
            assert v["variations"]["refined"]["hard"]==0
        if "metrics" in v:
            assert v["metrics"]["physical"]["struck"]>0
    runs={k:read(ROOT/"records"/k/"plan.json")["version"] for k in ("r24_data","r24_speed",*trains,contracts,tag)}
    info=dict(schema="ft24-revision",source=sha(SRC/"manifest.json"),files=read(SRC/"manifest.json"),
         primary=tasks24.LOCK,training=sha(ROOT/"data/revision.json"),weights=files,programs=runs,
         time=dt.datetime.now(dt.timezone.utc).isoformat(),plan=PLAN,seeds=list(SEEDS),policy=cfg,stage="repeat",
         batch=32,protocol=sha(SRC/"FT24-confirmation.md"),resampling=[50000,.975,6242601])
    f=ROOT/"private/revision.json"
    write(f,info)
    print("LOCK",sha(f),cfg)

if __name__=="__main__":
    import sys
    freeze(sys.argv[1],sys.argv[2],sys.argv[3:])
