"""Stage release gates for an explicitly labelled development study only."""
from pathlib import Path
import sys
from gate32 import R,S,W,persist,digest,read,success
from datax import parent,FIRST,SIZE,CONFIG,PARENT_SHA


def panel():
    parent()
    assert not (R/"panelx.json").exists()
    jobs=success("data-base",1)["jobs"]+success("data-rest",3)["jobs"]
    assert [j["seed"] for j in jobs]==list(range(4))
    files={}
    modes=[0]*4
    for j in jobs:
        i=j["seed"]
        rec=read(R/("data-base" if i==0 else "data-rest")/f"new_{i}.json")["result"]
        assert rec["tag"]=="dev" and rec["n"]==64 and rec["first"]==FIRST+64*i and rec["config"]==CONFIG
        modes=[a+b for a,b in zip(modes,rec["modes"])]
        for desc in rec["files"]:
            k=desc["name"]
            f=S/("oracle" if k.startswith("material") else "data")/k
            assert k not in files and f.stat().st_size==desc["size"] and digest(f)==desc["sha"]
            files[k]=desc["sha"]
    assert modes==[64]*4 and len(files)==32
    persist("panelx",dict(role="diagnostic-only",files=files,first=FIRST,n=SIZE,config=CONFIG,modes=modes,parent=PARENT_SHA))
    print("DIAGNOSTIC",modes,len(files))


def seal():
    parent()
    assert read(R/"panelx.json")["role"]=="diagnostic-only"
    assert success("single",1)["jobs"][0]["arm"]=="baseline"
    assert read(R/"single/baseline_42.json")["result"]["status"]=="PASS"
    q=success("decisions",15)
    policies={}
    for j in q["jobs"]:
        path=R/"decisions"/(j["name"]+".json")
        z=read(path)["result"]
        assert z["n"]==64 and z["data"]=="cal" and not z["truth_inputs"]
        policies[path.name]=digest(path)
    assert len(policies)==15
    codes={str(f.relative_to(W)):digest(f) for sub in ("src","protocol") for f in (W/sub).glob("*") if f.is_file()}
    persist("xplan",dict(role="frozen-before-interventions",panel=digest(R/"panelx.json"),programs=codes,policies=policies,
                        parent=PARENT_SHA,seeds=list(range(42,47)),arms=list("RDT"),bootstrap=10000,rng=2026122832))
    print("SEALED",len(policies),len(codes))


def check():
    q=read(R/"xplan.json")
    assert q["panel"]==digest(R/"panelx.json")
    assert q["parent"]==PARENT_SHA
    for key,h in q["programs"].items():
        assert digest(W/key)==h,key
    for key,h in q["policies"].items():
        assert digest(R/"decisions"/key)==h,key
    return q


if __name__=="__main__":
    assert __debug__
    {"panel":panel,"seal":seal,"check":check}[sys.argv[1]]()
