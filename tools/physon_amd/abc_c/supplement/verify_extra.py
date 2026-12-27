"""Audit both attempts and verify the preregistered ordering on matched histories."""
import sys, os, json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from analysis_shared import load,digest,records,grid
from independent import cross_check
from secondary import evaluate
from verify import code_map,rounded,canonical

root=here.parents[3]
base=root/"results/abc_c"
supp=root/"results/abc_c_matched"
attempt=root/"results/abc_c_attempt"


def run():
    result=evaluate(supp/"records")
    rows=list(records(supp/"records","c-matched"))
    x=grid([r for r in rows if r["arm"]=="accum"],"correct",256,2)
    denom=grid([r for r in rows if r["arm"]=="accum"],"valid",256,2)
    cross_check(x-.5*denom,result["primary"],43900077,.95,denom)
    orig=digest(base/"records/lock.json")
    manifest=code_map()
    manifest["src/downstream.py"]=here/"downstream.py"
    manifest["src/secondary.py"]=here/"secondary.py"
    manifest["protocol/ABC-C-matched.md"]=root/"docs/ABC-C-matched.md"
    main=load(base/"budget.json")
    seconds=0.
    workers=0
    for path in (attempt,supp):
        marker=load(path/"records/additional.json")
        q=load(path/"records/c-matched/queue.json")
        assert marker["parent"]==orig and marker["utc"]<q["registered"]
        assert all(v==int(path==attempt) for v in q["codes"].values())
        assert sum(x["status"]=="done" for x in q["jobs"])==(4 if path==supp else 0)
        for key,h in marker["program"].items():
            if path==attempt and key=="src/downstream.py":continue
            assert digest(manifest[key])==h,key
        for worker in q["codes"]:
            a=load(path/"state"/worker/"lock.json")
            b=load(path/"state"/worker/"release.json")
            assert a["gpu"]==b["gpu"] and a["at"]<b["at"] and b["code"]==q["codes"][worker]
            assert all(not a[k]["process"] and not a[k]["reserved"] and a[k]["memory"]<512 and a[k]["load"]<=10
                       for k in ("before","after"))
            seconds+=b["seconds"]
            workers+=1
    diag=result["diagnostics"]
    n=diag["eligible"]
    d=diag["changed1024"]
    result["worst_rank_if_refined_labels_only"]=(n*result["methods"]["accum"]["rank"]-d)/min(512,n+d)
    result["budget"]=dict(extra_gpu_s=seconds,extra_leases=workers,
                          including_primary_gpu_hours=main["gpu_hours"]+seconds/3600,
                          including_primary_leases=main["workers"]+workers)
    return result


if __name__=="__main__":
    assert __debug__
    data=run()
    f=supp/"decision.json"
    if "--save" in sys.argv:
        with f.open("x",encoding="utf8",newline="\n") as g:g.write(canonical(data))
    assert rounded(data)==rounded(load(f))
    print("MATCHED PASS",data["diagnostics"],data["passed"],data["budget"])
