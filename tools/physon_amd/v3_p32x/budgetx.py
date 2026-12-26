"""Post-score reconciliation against actual accelerator lease and throughput receipts."""
import csv
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean
import json

from gate32 import W,R,S,read,digest


def write(root,name,rows):
    with (root/(name+".csv")).open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    final=read(R/"tables/summary.json")
    phases=[]
    leases=[]
    source={}
    for f in sorted(R.glob("*/queue.json"),key=lambda p:read(p)["registered"]):
        q=read(f)
        assert q.get("finished") and q["astra_calls"]==0
        phase=q["phase"]
        assert f.parent.name==phase
        versions={}
        for name,sha in q["sources"].items():
            candidates=[W/"src"/name,W/"protocol"/name,*sorted((W/"history").glob("*/"+name))]
            path=next((k for k in candidates if k.is_file() and digest(k)==sha),None)
            assert path is not None,(phase,name)
            versions[name]=str(path.relative_to(W))
        source[phase]=versions
        performance=[]
        gpu_seconds=0.
        peak=0
        for name,code in q["codes"].items():
            d=W/"state"/name
            a,b=[read(d/(k+".json")) for k in ("lock","release")]
            assert a["gpu"]==b["gpu"] and b["code"]==code
            for key,z in (("lock",a),("release",b)):
                assert dict(worker=name,kind=key,**z) in q["leases"]
            samples=read(d/"samples.json")
            loads=[z[2] for z in samples]
            highest=max((z[1] for z in samples),default=0)
            assert highest==(b["peak_MiB"] or 0)
            leases.append(dict(phase=phase,worker=name,gpu=a["gpu"],start=a["at"],end=b["at"],code=code,
                               seconds=b["seconds"],peak_mib=highest,probes=len(samples),
                               load_mean=mean(loads) if loads else "",probes_sha=digest(d/"samples.json")))
            performance.extend(loads)
            gpu_seconds+=b["seconds"]
            peak=max(peak,highest)
        ok=0
        cases=0
        runs=0
        for j in q["jobs"]:
            if j["status"]!="done":
                continue
            data=read(f.parent/(j["name"]+".json"))
            assert data["slot"]==j["slot"] and data["worker"]==j["worker"]
            ok+=1
            result=data["result"]
            if "work_units" in result:
                cases+=result["work_units"]
                runs+=result.get("scored_steps",0)
            elif phase in ("data-base","data-rest"):
                cases+=result["n"]
            elif phase=="single":
                cases+=result["unique_scenes"]
            elif phase=="decisions":
                cases+=result["n"]*(len(result["baseline_times"])+len(result["grid"]))
            elif phase=="interventions":
                cases+=sum(p["n"] for g in result["groups"] for p in g["branches"].values())
                runs+=180*sum(p["n"] for g in result["groups"] for p in g["branches"].values())
        phases.append(dict(phase=phase,workers=q["workers"],registered=q["registered"],finished=q["finished"],
             tasks=len(q["jobs"]),done=ok,failed=sum(j["status"]=="failed" for j in q["jobs"]),
             dispatch_s=q["wall_s"],gpu_s=gpu_seconds,peak_mib=peak,probes=len(performance),
             load_mean=mean(performance) if performance else "",jobs_per_gpu_h=3600*ok/gpu_seconds,
             units=cases,substeps=runs,units_per_gpu_s=cases/gpu_seconds if cases else ""))
    for j,left in enumerate(leases):
        for right in leases[:j]:
            if left["gpu"]==right["gpu"]:
                assert left["start"]>=right["end"] or left["end"]<=right["start"]
    root=R/"account"
    root.mkdir(exist_ok=False)
    write(root,"queues",phases)
    write(root,"leases",leases)
    (root/"versions.json").write_text(json.dumps(source,indent=2,sort_keys=True)+"\n")
    summary=dict(time_utc=datetime.now(timezone.utc).isoformat(),n_phases=len(phases),leases=len(leases),
                 no_overlap=True,gpu_hours=sum(q["gpu_s"] for q in phases)/3600,
                 nonzero=sum(x["code"]!=0 for x in leases),peak_mib=max(x["peak_mib"] for x in phases),
                 scored_rollouts=sum(q["units"] for q in phases if q["substeps"]>0),
                 scored_substeps=sum(q["substeps"] for q in phases),
                 script_sha=digest(Path(__file__)),astra_calls=0)
    assert summary["scored_rollouts"]==final["trajectories"] and summary["scored_substeps"]==final["substeps"]
    (root/"usage.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(summary)


if __name__=="__main__":
    main()
