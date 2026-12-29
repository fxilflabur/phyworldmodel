"""Summarize actual lease windows, synchronized stages, effective counts and training curves."""
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import csv
import sys
import json
import numpy as np
from publish25 import output
import verify25 as v


def seconds(t):
    return datetime.fromisoformat(t.replace("Z","+00:00")).timestamp()


def category(tag):
    if tag in ("acquire00","gatherA","gatherB","gatherC"):
        return "dataset"
    if tag.startswith("fit"):
        return "training"
    if tag.startswith("test_"):
        return "test"
    if tag.startswith("repeat_"):
        return "repeat"
    if tag.startswith("diagnostic_"):
        return "diagnostic"
    if tag.startswith("show_"):
        return "examples"
    if tag.startswith("pilot"):
        return "pilots"
    return tag


def job(path):
    status = int((path/"rc").read_text().strip())
    stamp = lambda k:(path/k).read_text().strip()
    row = dict(start=stamp("start"),end=stamp("end"),source=stamp("source"),status=status,group=category(path.name))
    if status!=0:
        assert path.name=="pilot3" and status==77 and not (path/"acquired").exists()
        return row
    acquired = stamp("acquired")
    device = int(stamp("gpu"))
    assert device in (4,5,7)
    assert (device==7)==path.name.startswith("m")
    with (path/"samples.csv").open(encoding="utf8") as f:
        samples = list(csv.reader(f))[1:]
    assert all(int(q[1])==device for q in samples)
    data = np.array([[float(v) for v in q[2:]] for q in samples])
    time_log = path/"timing.jsonl"
    timing = [json.loads(line) for line in time_log.read_text().splitlines()] if time_log.exists() else []
    ledger = defaultdict(float)
    for step in timing:
        ledger[step["name"]] += step["seconds"]
    row.update(acquired=acquired,device={4:"A",5:"B",7:"C"}[device],lease_s=seconds(row["end"])-seconds(acquired),
               intervals=len(data),sample_interval_s=.5,peak_device_mib=float(data[:,0].max()),
               activity_mean=float(data[:,1].mean()),activity_p90=float(np.quantile(data[:,1],.9)),
               peak_allocated_mib=max([q["peak_mib"] for q in timing]+[0]),
               power_mean=float(data[:,2].mean()),timed_s=dict(ledger))
    return row


def summarize(entries):
    aggregate = {}
    subsets = {x:[r for r in entries.values() if r["group"]==x and not r["status"]]
               for x in sorted({r["group"] for r in entries.values()})}
    subsets["primary"] = subsets["test"]+subsets["repeat"]
    subsets["all"] = [r for r in entries.values() if r["status"]==0]
    subsets["multi"] = [r for k,r in entries.items() if k.startswith("m") and r["status"]==0]
    for name,group in subsets.items():
        elapsed = max(seconds(r["end"]) for r in group)-min(seconds(r["start"]) for r in group)
        total = sum(r["lease_s"] for r in group)
        obs = sum(r["intervals"] for r in group)
        info = dict(launches=len(group),wall_s=elapsed,leased_s=total,gpu_h=total/3600,
                    peak_mib=max(r["peak_device_mib"] for r in group),samples=obs,
                    average_activity=sum(r["activity_mean"]*r["intervals"] for r in group)/obs,
                    mean_power=sum(r["power_mean"]*r["intervals"] for r in group)/obs)
        counts = dict(test=704*2*8,repeat=512*2*8,primary=1216*2*8,diagnostic=256*2*8,mtest=128*2*4)
        if name in counts:
            info.update(paired_examples=counts[name],per_gpu_hour=counts[name]*3600/total)
        aggregate[name]=info
    return aggregate


def run(raw,archive):
    inputs = v.source_test()
    records = raw/"records"
    rows = {d.name:job(d) for d in sorted(records.iterdir()) if (d/"rc").is_file()}
    summaries = summarize(rows)
    metrics = {}
    for name,path in (("single",records/"baseline1/baseline.json"),("multi",records/"mbench/baseline.json")):
        batches = v.read(path)["batches"]
        samples = [q for q in batches if q["batch"]==128 and not q["warmup"]]
        metrics[name] = dict(batches=batches,rate=sum(q["batch"] for q in samples)/sum(q["seconds"] for q in samples),
                             peak_mib=max(q["peak_mib"] for q in samples))
    cost = dict(jobs=rows,groups=summaries,benchmarks=metrics,optimizer=v.read(records/"learnbench/benchmark.json"))
    traces = {}
    multi = v.read(v.ROOT/"multi/lock.json")
    for s in v.SEEDS:
        meta = v.read(raw/"private/weights"/f"lift_{s}.json")
        assert inputs["weights"][str(s)]==meta["sha"]
        traces[f"D_{s}"]=meta
        if s in multi["seeds"]:
            for arm in "MV":
                meta = v.read(raw/"private/multi"/f"{arm}_{s}.json")
                assert meta["sha"]==multi["weights"][str(s)][arm]
                traces[f"{arm}_{s}"]=meta
    integration = dict(cpu=v.read(archive/"CPU-audit.json"),bridge=v.read(raw/"private/bridge1/bridge.json"),
                       multi_demo={mode:v.read(records/"mshow"/("show_"+mode+".json"))
                                   for mode in ("trio","quad","long")})
    output(v.ROOT/"compute.json",cost)
    output(v.ROOT/"training.json",traces)
    output(v.ROOT/"replay.json",integration)
    for key in ("training","primary","diagnostic","multi","all"):
        print(key,summaries[key])


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
