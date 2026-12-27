"""Reconcile FT7C gate, development decision, shared measurements and autonomous trajectory tests."""
from pathlib import Path
import sys
import numpy as np
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
R=ROOT/"results/amd_v04_ft7c"
sys.path.insert(0,str(SRC.parent/"v4_observer"))
from verify7 import (read,result,sha,table,check_files,check_queue,panel,physical,cells,
                     verify_pairs,direct_intervals,close,SEEDS)
from tests7c import FIXED,SPLITS,TAGS,compare,decide


def training():
    assert check_queue(R,"pilot",1)["finished"]<check_queue(R,"screen",2)["registered"]
    a=result(R,"pilot","profileC_101")
    assert a["status"]=="PASS"
    fast=max(a["trials"],key=lambda x:x[x["selected"]]["rate"])
    assert a["batch"]==fast["eager"]["batch"] and a["graph"]==(fast["selected"]=="graph")
    assert all(v>0 for v in a["grads"].values())
    assert all((v>0)==(k in ("T","H")) for k,v in a["controlled"].items())
    held=[]
    base=read(R.parent/"amd_v04_observer/lock.json")
    lock=read(R/"lock.json")
    for s in SEEDS:
        z=result(R,"screen" if s<103 else "expand",f"fitC_{s}")
        assert z["work_units"]==10240 and z["graph"]==a["graph"] and z["batch"]==a["batch"]
        assert z["parent"]==base["weights"][f"FT2_{s}.pt"] and z["hash"]==lock["weights"][f"Heads_{s}.pt"]
        score=[p["dev"] for p in z["trace"]]
        assert z["chosen"]==np.argmin(score)+1 and z["best"]==min(score) and len(score)==10
        if s<103:
            held.extend(z["checks"])
    chosen=read(R/"decision.json")
    assert lock["decision"]==sha(R/"decision.json")
    assert check_queue(R,"screen",2)["finished"]<chosen["at"]<check_queue(R,"expand",6)["registered"]
    assert check_queue(R,"expand",6)["finished"]<lock["at"]
    assert check_queue(R,"test",1)["finished"]<lock["at"]
    assert chosen["seeds"]==[101,102] and chosen["code"]==sha(SRC/"learn7c.py")
    assert lock["dependency"]==sha(SRC.parent/"v4_ft7b/separate7.py")
    local={k:np.mean([t[k] for t in held],0) for k in ("L","G","T","H")}
    for k,arr in local.items():
        np.testing.assert_allclose(chosen["dev"][k],arr)
    gain=local["H"][0]/local["L"][0]-1.
    prob=local["H"][3]/local["G"][3]-1.
    close(chosen["metric"],gain)
    close(chosen["brier"],prob)
    assert chosen["expand"] and (gain<=-.003 or prob<=-.01)
    test=result(R,"test","trialC_101")
    assert test["status"]=="PASS" and all(t["finite"] and t["hidden"] and
           (t["change"]>0)==(k in ("T","H")) for k,t in test["heads"].items())


def material():
    last={x["tag"]:x for x in table(R,"identification") if x["group"]=="main" and x["frame"]=="48"}
    fixed={}
    for tag in [k for k in TAGS if k[-1] in "LTGH"]:
        a=np.loadtxt(R/"tables"/f"fixed_{tag}.csv",delimiter=",",skiprows=1).reshape(320,8,-1)
        assert (a[...,0]==np.arange(320)[:,None]).all() and (a[...,2]==np.arange(101,109)).all()
        arr=a[...,3:]
        assert np.isfinite(arr).all() and arr.shape[-1]==len(FIXED)
        np.testing.assert_allclose(arr[...,0],.5*(arr[...,1]/.26+arr[...,2]/.0096),atol=1.e-12)
        for j,k in enumerate(FIXED):
            close(last[tag][k],arr[:256,:,j].mean())
        fixed[tag]=arr[:,:,None,:]
        np.testing.assert_array_equal(fixed[tag][...,10:],fixed[tag.split("_")[0]+"_L"][...,10:])
    return fixed


def main(hashes=True):
    assert __debug__
    count=check_files(R,SRC) if hashes else 0
    training()
    q=panel(R,SRC,"FT7C",SPLITS,[2700000,2710000],[2026127301,2026127302],[2026127311,2026127312])
    old=R.parent/"amd_v04_observer/lock.json"
    assert sha(old)==q["parent"] and q["policy"]==read(old)["policies"]["FT2"]
    assert q["paths"]==list(TAGS) and q["rng"]==2026127350 and q["bootstrap"]==50000
    summary=read(R/"tables/summary.json")
    assert sha(SRC/"summary7c.py")==summary["program"]
    assert physical(R,summary,q,["FT2"],TAGS,SPLITS,"FT7C")["nonzero"]==0
    items,rows=cells(R,["FT2"],TAGS,SPLITS)
    raw=items["FT2"]
    fixed=material()
    contrasts=compare(raw,fixed)
    verify_pairs(table(R,"paired"),contrasts)
    results=decide(contrasts,[dict(z,vel=float(z["vel"])) for z in rows])
    verify_pairs(table(R,"gates"),results)
    verify_pairs(summary["gates"],results)
    matrix=[]
    for row in results:
        left=row["mode"]+"_H"
        right=row["mode"]+"_"+row["ref"]
        if row["kind"]=="material":
            matrix.append(fixed[left][:256,:,-1,0]-fixed[right][:256,:,-1,0])
        else:
            matrix.append(raw[left][:256,:,0]-raw[right][:256,:,0])
    direct_intervals(np.stack(matrix,-1),q["rng"],results)
    print("PASS FT7C",count,"files, material and trajectory tests verified,",summary["trajectories"],"rollouts")


if __name__=="__main__":
    main()
