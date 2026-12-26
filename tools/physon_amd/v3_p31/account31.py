"""Check actual GPU leases, completed jobs, commits of source snapshots and surviving weights."""
import csv
import json
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean
from common import W,S,read_json,digest,save_json
from freeze31 import check_lock

R=W/"records"


def build():
    seal=check_lock()
    panel=read_json(R/"panel.json")
    assert digest(S/"data/blind.pt")==panel["heldout_sha"]
    n=0
    import os
    for f,h in seal["weights"].items():
        root=Path(os.environ["Q"]) if f.startswith("AP_") else S
        assert digest(root/"models"/f)==h
        n+=1
    leases=[]
    phases=[]
    source_versions={}
    for path in sorted(R.glob("*/queue.json"),key=lambda p:read_json(p)["registered"]):
        q=read_json(path)
        phase=q["phase"]
        assert q["finished"]>=q["registered"] and q["astra_calls"]==0
        assert len(q["leases"])==q["workers"]*2
        assert phase==path.parent.name
        assert all(j["status"] in ("done","failed","pending") for j in q["jobs"])
        version={}
        for name,h in q["sources"].items():
            originals=[W/"src"/name,W/"protocol"/name,*sorted((W/"history").glob("*/"+name))]
            match=next((p for p in originals if p.is_file() and digest(p)==h),None)
            assert match is not None,(phase,name,h)
            version[name]=str(match.relative_to(W))
        source_versions[phase]=version
        snapshots=[]
        seconds=0.
        top=0
        for worker,code in q["codes"].items():
            state=W/"state"/worker
            l,r=(read_json(state/(v+".json")) for v in ("lock","release"))
            assert l["gpu"]==r["gpu"] and code==r["code"] and r["seconds"]>0
            for name,d in [("lock",l),("release",r)]:
                assert dict(worker=worker,kind=name,**d) in q["leases"]
            samples=read_json(state/"samples.json")
            mem=max([v[1] for v in samples],default=0)
            util=[v[2] for v in samples]
            assert mem==(r["peak_MiB"] or 0)
            seconds+=r["seconds"]
            snapshots+=util
            top=max(top,mem)
            leases.append(dict(phase=phase,worker=worker,gpu=l["gpu"],start=l["at"],end=r["at"],
                               code=code,seconds=r["seconds"],n=len(samples),peak_mib=mem,
                               mean_load=mean(util) if util else "",n_above_80=sum(x>=80 for x in util),
                               samples_sha=digest(state/"samples.json")))
        jobs=[j for j in q["jobs"] if j["status"]=="done"]
        windows=0
        for j in jobs:
            rec=read_json(path.parent/(j["name"]+".json"))
            assert rec["worker"]==j["worker"] and rec["slot"]==j["slot"]
            windows+=rec["result"].get("train_windows",0)
        phases.append(dict(phase=phase,registered=q["registered"],finished=q["finished"],workers=q["workers"],
                           submitted=len(q["jobs"]),completed=len(jobs),exit_failures=sum(x!=0 for x in q["codes"].values()),
                           wall_s=q["wall_s"],lease_s=seconds,peak_mib=top,samples=len(snapshots),
                           mean_load=mean(snapshots) if snapshots else "",job_per_gpu_hour=len(jobs)*3600/seconds,
                           training_windows=windows,train_windows_per_lease_s=windows/seconds))
    for idx,a in enumerate(leases):
        for b in leases[:idx]:
            if a["gpu"]==b["gpu"]:
                assert a["start"]>=b["end"] or b["start"]>=a["end"]
    out=R/"account"
    out.mkdir(exist_ok=False)
    for name,rows in [("leases",leases),("queues",phases)]:
        with (out/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    save_json(out/"source_versions.json",source_versions)
    meta=dict(at=datetime.now(timezone.utc).isoformat(),queues=len(phases),n_leases=len(leases),
              checked_weights=n,gpu_hours=sum(z["seconds"] for z in leases)/3600,
              nonzero=sum(v["code"]!=0 for v in leases),no_overlap=True,peak_mib=max(x["peak_mib"] for x in leases),
              astra_calls=0)
    save_json(out/"usage.json",meta)
    print(meta)


if __name__=="__main__":
    build()
