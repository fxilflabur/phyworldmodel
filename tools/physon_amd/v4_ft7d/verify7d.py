"""Offline independent FT7D verification, including the six-way correction and cost gate."""
import numpy as np
from pathlib import Path
import sys
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
R=ROOT/"results/amd_v04_ft7d"
sys.path.insert(0,str(SRC.parent/"v4_observer"))
from verify7 import (read,sha,table,result,check_queue,check_files,panel,cells,physical,verify_pairs,
                     direct_intervals,close)
from contrast7d import SPLITS,LABELS,contrasts,verdict


def main(hashes=True):
    assert __debug__
    count=check_files(R,SRC) if hashes else 0
    q=panel(R,SRC,"FT7D",SPLITS,[2800000,2810000,2820000],[2026127401,2026127402,2026127403],[2026127411,2026127412,2026127413])
    for label,root in (("parent","observer"),("bridge","ft7b"),("combined","ft7c")):
        assert q[label]==sha(R.parent/("amd_v04_"+root)/"lock.json")
    c=read(R.parent/"amd_v04_ft7c/lock.json")
    assert q["weights"]==c["weights"] and q["policy"]==c["policy"]
    assert q["paths"]==list(LABELS) and q["rng"]==2026127450 and q["bootstrap"]==50000
    assert check_queue(R,"pilot",1)["finished"]<q["at"]
    assert q["pilot"]==sha(R/"pilot/dryD_101.json")
    t=result(R,"pilot","dryD_101")
    assert t["status"]=="PASS" and t["initial_equal"] and t["transfer_changes"] and t["correspondence"]["equal"]
    summary=read(R/"tables/summary.json")
    assert sha(SRC/"summary7d.py")==summary["program"]
    assert not physical(R,summary,q,["FT2"],LABELS,SPLITS,"FT7D")["nonzero"]
    raw,metrics=cells(R,["FT2"],LABELS,SPLITS)
    data=raw["FT2"]
    values=contrasts(data,"main")+contrasts(data,"stress")
    verify_pairs(table(R,"paired"),values)
    out,final=verdict(values,metrics,table(R,"performance"))
    verify_pairs(table(R,"gates"),out)
    verify_pairs(summary["summary"],final)
    effects=np.stack([data[v["mode"]+"_HR"][:512,:,0]-data[v["mode"]+"_"+v["ref"]][:512,:,0] for v in out],-1)
    direct_intervals(effects,q["rng"],out)
    assert len(out)==8 and len(final)==2
    for v in out:
        assert v["ci"]==(97.5 if v["ref"]=="GR" else 100-5/6)
        assert v["passed"]==(v["hi"]<0 and v["wins"]>=6 and v["velocity"]<=.02 and v["f1"]>=-.01 and v["fp"]==0.)
    expected="HR" if all(x["approved"] for x in final) else "R"
    assert summary["recommended"]==expected
    curves={(v["tag"],v["group"],int(v["frame"])):v for v in table(R,"curve")}
    assert len(curves)==len(LABELS)*32*3
    for row in metrics:
        k,g=row["tag"],row["group"]
        for tick,col in ((48,"post48"),(52,"pos4"),(56,"pos8"),(64,"pos")):
            close(curves[k,g,tick]["mean"],row[col])
        v=np.mean([float(curves[k,g,t]["mean"]) for t in range(49,65)])
        np.testing.assert_allclose(v,float(row["window"]),rtol=1.e-6)
    print("PASS FT7D",count,"files,",summary["trajectories"],"rollouts, recommendation",expected)


if __name__=="__main__":
    main()
