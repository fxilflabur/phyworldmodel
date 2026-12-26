"""Summarize the separate numerical parity and runtime measurements."""
from gate32 import R,S,W,digest,read,success
from memory4 import check
from statistics import median
import json
import csv
import numpy as np


def write(key,rows):
    with (R/f"tables/{key}.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    lock=check()
    q=success("benchmark-r1",16)
    assert lock["at"]<success("samples",1)["registered"]<q["registered"]
    assert digest(R/"samples/prepareMem_0.json")==digest(R/"samples/independent_0.json")
    samples=read(R/"samples/prepareMem_0.json")["result"]
    assert all(digest(W/"prefixes"/k)==h for k,h in samples["files"].items())
    logs=[]
    parity=[]
    for i in range(101,117):
        z=read(R/f"benchmark-r1/mem_{i}.json")["result"]
        assert len(z["groups"])==4
        for v in z["groups"]:
            header=dict(seed=i,offset=v["offset"],size=v["size"],origin=v["origin"])
            p=v["equality"]
            parity.append(dict(**header,exact=p["all"],changed=p["changed_first"],mask=p["changed_live"],
                               dx=p["max_x"],dv=p["max_v"]))
            for j,k in enumerate(v["order"]):
                q=v["perf"][k]
                assert q["finite"] and q["violations"]==0 and max(q["residual"])<=32*np.finfo(np.float32).eps
                logs.append(dict(**header,variant=k,order=j,seconds=q["seconds"],cuda_ms=q["gpu_ms"],peak=q["peak"],
                                 transfer=q["transfer_s"],steps=q["steps"]))
    curves=[]
    for sz in (64,):
        for o in (19,32):
            stats={}
            x=[r for r in logs if r["size"]==sz and r["origin"]==o]
            valid=all(r["exact"] for r in parity if r["size"]==sz and r["origin"]==o)
            for k in ("old","standard","fast"):
                subset=[v for v in x if v["variant"]==k]
                times=[v["seconds"] for v in subset]
                stats[k]=dict(size=sz,origin=o,variant=k,measurements=len(times),exact=valid,
                              median=median(times),p95=float(np.quantile(times,.95)),peak=max(v["peak"] for v in subset),
                              throughput=len(times)*sz/sum(times))
            for r in stats.values():
                r.update(vs_old=r["median"]/stats["old"]["median"],memory_ratio=r["peak"]/stats["old"]["peak"],
                         vs_standard=r["median"]/stats["standard"]["median"])
                curves.append(r)
    chosen=[q for q in curves if q["variant"]=="fast"]
    verdict=all(a["exact"] and a["vs_standard"]<1 for a in chosen)
    cost=all(a["vs_old"]<=2 and a["memory_ratio"]<=2 for a in chosen if a["size"]==64)
    (R/"tables").mkdir()
    write("performance",curves)
    write("samples",logs)
    write("identical",parity)
    summary=dict(stage="FT4M",option=lock["option"],role="post-confirmation engineering equivalence only",approved=verdict,
                 cost64=cost,n=128,comparisons=len(parity),identical=sum(r["exact"] for r in parity),
                 trajectories=sum(v["size"] for v in logs),substeps=sum(v["size"]*v["steps"] for v in logs),
                 configuration=lock["config"],lock=digest(R/"lock.json"),astra_calls=0)
    with (R/"tables/summary.json").open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
    print(summary,chosen)


if __name__=="__main__":
    main()
