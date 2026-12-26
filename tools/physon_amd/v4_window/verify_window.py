"""Portable FT2 checkpoint, recipe, paired training and threshold audits."""
from pathlib import Path
import sys
import numpy as np
from statistics import mean
SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
R=TOP/"results/amd_v04_window"
FT=R.parent/"amd_v04_ft"
sys.path.insert(0,str(SRC.parent/"v4_ft"))
from verify4 import pinned,read,check_queue,policy,audit_leases,table,sha,check_files


def fit(row):
    assert row["batch"]==16 and row["epochs"]==3 and row["windows"]==3*4096 and row["lr"]==.0001
    best=min(row["curve"],key=lambda r:r["valid"])
    assert row["chosen"]==best["epoch"] and row["best"]==best["valid"] and row["delta"]>0
    assert np.isfinite([r["train"]+r["valid"] for r in row["curve"]]).all()


def selection():
    q=read(R/"choose.json")
    assert q["parent"]==sha(FT/"frozen.json") and q["seeds"]==[201,202,203,204]
    stats={}
    for name in ("C","MORE","HARD","STE"):
        scores=[]
        for s in q["seeds"]:
            f=FT/f"screen-eval/validateC_{s}.json" if name=="C" else R/f"adapt-eval/dev{name}_{s}.json"
            scores.append(read(f)["result"])
        entry={"score":mean(v["objective"] for v in scores)}
        for key in ("76","128"):
            entry[key]={k:mean(v["summary"][key]["dev"]["write"][k] for v in scores)
                        for k in ("end","p16","velocity","f1","nll","criteria","window")}
        stats[name]=entry
    assert stats==q["statistics"]
    lowest=min(stats,key=lambda k:stats[k]["score"])
    gain=1-stats[lowest]["score"]/stats["C"]["score"]
    changes=[1-stats[lowest][o]["velocity"]/stats["C"][o]["velocity"] for o in ("76","128")]
    pick="C" if gain<.005 and max(changes)<.02 else lowest
    assert q["minimum"]==lowest and pick==q["champion"]=="STE"
    assert q["reduction"]==gain and changes==q["velocity_reduction"]
    return q


def main(hashes=True):
    assert __debug__
    n=check_files(R,SRC) if hashes else 0
    lock=pinned("frozen.json",R,SRC)
    prev=read(FT/"frozen.json")
    assert sha(FT/"frozen.json")==lock["parent"]
    assert sha(FT/"sources.json")==sha(R/"sources.json")
    assert lock["choice"]==sha(R/"choose.json") and len(lock["weights"])==28
    check_queue(R,"pilot",1)
    p=read(R/"pilot/pilotW_201.json")["result"]
    assert p["status"]=="PASS" and p["gradients"]["equal_forward"] and p["gradients"]["different_gradients"]>0
    assert all(row["hard_exact"] and row["ste_exact"] and row["windows"]==4 and row["n"]==16 for row in p["checks"])
    assert p["setting"]=={"batch":16,"graph":True}
    q=selection()
    assert read(R/"adapt-eval/queue.json")["finished"]<q["at"]<read(R/"refit/queue.json")["registered"]
    for phase,seeds,targets in (("adapt",range(201,205),{"MORE","HARD","STE"}),("refit",range(101,117),{"STE"})):
        tasks=check_queue(R,phase,len(seeds))
        perf=check_queue(R,phase+"-eval",len(seeds)*len(targets))
        assert tasks["finished"]<perf["registered"] and perf["finished"]<lock["at"]
        for s in seeds:
            info=read(R/phase/f"{phase}_{s}.json")["result"]
            initial=("screen" if phase=="adapt" else "fit")+f"_C_{s}.pt"
            assert info["prior"]==prev["weights"][initial]
            assert {z["kind"] for z in info["runs"]}==targets
            assert info["cache"]["fit"]["windows"]==4096 and info["cache"]["dev"]["windows"]==512
            for v in info["runs"]:
                fit(v)
                method=v["kind"]
                report=R/(phase+"-eval")/f"dev{method}_{s}.json"
                assert lock["policies"][str(report.relative_to(R).as_posix())]==sha(report)
                selected=read(report)["result"]
                assert selected["weights"]==v["weights"]==lock["weights"][f"{phase}_{method}_{s}.pt"]
                policy(selected)
    usage=audit_leases(R)
    assert usage["nonzero"]==0
    assert len(table(R,"fit"))==28 and len(table(R,"dev"))==112
    print("PASS FT2",n,"files, 28 continuations, hard-forward parity and replay, selected",q["champion"],
          round(usage["gpu_hours"],5),"GPU h")


if __name__=="__main__":
    main()
