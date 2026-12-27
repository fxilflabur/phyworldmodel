"""FT7B export-only correction. Reuse every locked scorer and gate unchanged."""
from itertools import islice
from contrast7b import CONDITIONS
import io
import csv
from summary7b import (TAGS,LABELS,original,check,read,R,S,W,success,digest,collect,OUT,PARENTS,write as create_table,details,
                      SPLITS,np,event_metrics,packet_metrics,average,median,pairs,gates,json)


def write(name,records):
    # First recovery wrote the correct CSVs before a missing name stopped the JSON decision.
    rows=list(records)
    file=OUT/(name+".csv")
    if not file.exists():
        return create_table(name,rows)
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    assert stream.getvalue().encode("utf8")==file.read_bytes(),name


def main():
    assert __debug__ and TAGS==LABELS
    original(True)
    lock=check()
    assert lock["at"]<read(R/"panel.json")["at"]<success("score",32)["registered"]
    raw,pkt,modes,timing,n,steps=collect()
    metrics=[]
    seeds=[]
    events=[]
    speed=[]
    # Original exporter stopped in list(rows), before it opened the first CSV.
    assert not (OUT/"summary.json").exists()
    OUT.mkdir(exist_ok=True)
    for p in PARENTS:
        for tag in LABELS:
            x=raw[p][tag]
            write(f"cells_{p}_{tag}",islice(details(x,modes),len(modes)*len(x[0])))
            for group,(a,b) in SPLITS.items():
                assert np.bincount(modes[a:b]).tolist()==[(b-a)//4]*4
                header=dict(prior=p,tag=tag,group=group,n=b-a)
                scores=[event_metrics(x[a:b,j]) for j in range(8)]
                seeds.extend(dict(**header,seed=101+j,**s) for j,s in enumerate(scores))
                metrics.append(dict(**header,**average(scores),p95=float(np.quantile(x[a:b,:,0].mean(1),.95))))
                for i,f in enumerate(lock["times"]):
                    events.append(dict(**header,frame=f,**average([packet_metrics(pkt[p][tag][a:b,j,i]) for j in range(8)])))
            data=[v for v in timing if v["prior"]==p and v["tag"]==tag and v["group"]=="main"]
            dt=[v["seconds"] for v in data]
            assert len(dt)==32
            m=median(dt)
            high=max(v["peak"] for v in data)
            if tag.endswith("_K"):
                old,peak=m,high
            speed.append(dict(prior=p,tag=tag,n=len(dt),median=m,p95=float(np.quantile(dt,.95)),peak=high,
                              throughput=64*len(dt)/sum(dt),vs_k=m/old,memory_ratio=high/peak))
    contrasts=pairs(raw)
    verdict=gates(contrasts,metrics)
    for key,rows in (("seeds",seeds),("metrics",metrics),("paired",contrasts),("events",events),
                     ("performance",speed),("timing",timing),("gates",verdict)):
        write(key,rows)
    summary=[]
    for p in PARENTS:
        for c in CONDITIONS:
            vals={x["ref"]:x["passed"] for x in verdict if x["prior"]==p and x["mode"]==c}
            summary.append(dict(prior=p,mode=c,drop_stiffness=vals["M"],quality=vals["K"] and vals["N"],memory=vals["I"]))
    final=dict(stage="FT7B",trajectories=n,substeps=steps,scenes=320,main=256,low=64,residual={k:max(t[k] for t in timing)
               for k in ("force","torque","momentum")},decisions=summary,violations=0,astra_calls=0,program=digest(W/"src/close7b.py"),intermediate=digest(W/"src/finish7b.py"),original=digest(W/"src/summary7b.py"),
               lock=digest(R/"lock.json"),panel=digest(R/"panel.json"))
    with (OUT/"summary.json").open("x",encoding="utf8") as f:
        json.dump(final,f,indent=2,allow_nan=False)
        f.write("\n")
    print(final,flush=True)


if __name__=="__main__":
    main()
