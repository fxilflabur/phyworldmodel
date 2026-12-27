"""FT7B independent offline recheck, including frozen and corrected export provenance."""
from pathlib import Path
import sys
import numpy as np
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
R=ROOT/"results/amd_v04_ft7b"
sys.path.insert(0,str(SRC.parent/"v4_observer"))
from verify7 import (read,result,sha,table,check_files,check_queue,panel,physical,cells,
                     verify_pairs,direct_intervals)
from contrast7b import LABELS,SPLITS,PARENTS,pairs,gates


def main(hashes=True):
    assert __debug__
    count=check_files(R,SRC) if hashes else 0
    q=panel(R,SRC,"FT7B",SPLITS,[2600000,2610000],[2026127201,2026127202],[2026127211,2026127212])
    f=R.parent/"amd_v04_observer/lock.json"
    assert sha(f)==q["parent"] and q["weights"]==read(f)["weights"] and q["policies"]==read(f)["policies"]
    assert q["paths"]==list(LABELS) and q["rng"]==2026127250 and q["bootstrap"]==50000
    assert check_queue(R,"pilot",1)["finished"]<q["at"]
    assert sha(R/"pilot/probeB_101.json")==q["pilot"]
    test=result(R,"pilot","probeB_101")
    assert test["status"]=="PASS" and all(v["parity"]["equal"] and v["controls"] for v in test["experiments"].values())
    summary=read(R/"tables/summary.json")
    for key,name in (("original","summary7b"),("intermediate","finish7b"),("program","close7b")):
        assert sha(SRC/f"{name}.py")==summary[key]
    assert not physical(R,summary,q,PARENTS,LABELS,SPLITS,"FT7B")["nonzero"]
    data,metrics=cells(R,PARENTS,LABELS,SPLITS)
    contrasts=pairs(data)
    verify_pairs(table(R,"paired"),contrasts)
    outcomes=gates(contrasts,metrics)
    verify_pairs(table(R,"gates"),outcomes)
    arr=np.stack([data[t["prior"]][t["mode"]+"_R"][:256,:,0]-
                  data[t["prior"]][t["mode"]+"_"+t["ref"]][:256,:,0] for t in outcomes],-1)
    direct_intervals(arr,q["rng"],outcomes)
    assert len(summary["decisions"])==4
    for v in summary["decisions"]:
        g={t["ref"]:t["passed"] for t in outcomes if t["prior"]==v["prior"] and t["mode"]==v["mode"]}
        assert g["M"]==v["drop_stiffness"] and g["I"]==v["memory"] and (g["K"] and g["N"])==v["quality"]
    print("PASS FT7B",count,"files, all 16 gates, 32 paired method streams,",summary["trajectories"],"rollouts")


if __name__=="__main__":
    main()
