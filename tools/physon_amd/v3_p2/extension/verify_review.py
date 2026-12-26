"""Verify the incremental P2 panel without raw measurements or torch."""
from datetime import datetime
from pathlib import Path
import csv
import json
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import verify_p2 as primary

R=primary.R/"extension"
SRC=Path(__file__).resolve().parent
SEEDS=range(42,47)
PHASES=("pair-gen","tbench","tiny","rbench","newpolicy","review-first","review-rest")
match=primary.match


def read(file):
    return json.loads((R/file).read_text(encoding="utf8"))


def rows(table):
    with (R/"analysis"/(table+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def job(seed,task):
    phase="review-first" if seed==42 else "review-rest"
    return read(f"{phase}/{task}_{seed}.json")["result"]


def main(check_hashes=True):
    if not __debug__:
        raise RuntimeError("Assertions required")
    if check_hashes:
        included=primary.manifest(primary.R/"SHA256SUMS")
        assert all(p in included for p in R.rglob("*") if p.is_file())
    locked=read("locked.json")
    assert locked["primary_sha"]==primary.sha(primary.R/"seal.json")
    assert len(locked["artifacts"])==15
    assert locked["protocol_sha"]==primary.sha(primary.ROOT/"docs/PROTOCOL-v0.3-P2-review.md")
    panel=read("panel.json")
    result=read("analysis/summary.json")
    assert panel["independent_pairs"]==result["independent_units"]==256
    assert result["paired_rollouts"]==512 and result["bootstrap"]==10000
    assert result["primary_verdict_unchanged"] and result["astra_calls"]==0
    leases,seconds=0,0.
    for phase in PHASES:
        q=read(f"{phase}/queue.json")
        assert q["astra_calls"]==0 and all(x["status"]=="done" for x in q["jobs"])
        assert q["workers"]==len(q["codes"]) and not any(q["codes"].values())
        assert len(q["leases"])==2*q["workers"]
        for name in q["codes"]:
            a,b=sorted([x for x in q["leases"] if x["worker"]==name],key=lambda v:v["kind"])
            assert a["kind"]=="lock" and b["kind"]=="release" and b["code"]==0
            assert a["gpu"]==b["gpu"] and a["at"]<b["at"] and b["seconds"]>0
            for sample in [a["before"],a["after"]]:
                assert sample["uuid"]==a["uuid"] and not sample["process"] and not sample["reserved"]
                assert sample["memory"]<512 and sample["load"]<=10
            if a["gpu"] not in q["eligible"]:
                extra=read(f"{phase}/{name}_recheck.json")
                assert len(extra["samples"])==2 and all(x["uuid"]==a["uuid"] for x in extra["samples"])
            seconds+=b["seconds"]
            leases+=1
        if phase.startswith("review-"):
            assert datetime.fromisoformat(locked["at"])<datetime.fromisoformat(q["registered"])
            for name,h in q["sources"].items():
                path=(primary.ROOT/"docs"/name if name.endswith(".md") else
                      (SRC.parent if name=="launch.py" else SRC)/name)
                assert primary.sha(path)==h,name
    assert read("pair-gen/generate_42.json")["result"]["runs"]==512
    for seed in SEEDS:
        for task in ("tiny","newpolicy"):
            rec=read(f"{task}/{task}_{seed}.json")["result"]
            assert rec["weights_sha"]==locked["artifacts"][f"{task}_{seed}.pt"]
        for group in ("nominal","stress"):
            assert panel[group]["modes"]==[64]*4
            t=job(seed,"trial")["groups"][group]
            assert t["origins"]==2048 and max(t["f1_solver_steps"])<=24
    detailed=rows("per_seed")
    assert len(detailed)==700
    keys=("group","branch","budget","method")
    values={tuple(r[k] for k in keys):r for r in rows("routing")}
    assert len(values)==140
    for key,row in values.items():
        source=[r for r in detailed if tuple(r[k] for k in keys)==key]
        assert sorted(int(r["seed"]) for r in source)==list(SEEDS)
        for metric in ("f1","nll"):
            match(row[metric],statistics.mean(float(r[metric]) for r in source))
            if row[metric+"_lo"]:
                assert float(row[metric+"_lo"])<=float(row[metric])<=float(row[metric+"_hi"])
            if key[2] in ("0","100"):
                match(row[metric],values[(*key[:3],"original")][metric])
        assert float(row["f1"])<=float(values[(*key[:3],"oracle_f1")]["f1"])+1e-10
        assert float(row["nll"])>=float(values[(*key[:3],"oracle_nll")]["nll"])-1e-10
    for r in rows("gaps"):
        match(float(r["selection_gap"])+float(r["remaining_at_best"]),r["total_gap"])
        assert float(r["selection_gap"])>=-1.e-10
    contrasts={(r["group"],r["budget"],r["comparison"]):r for r in rows("paired")}
    for (group,budget,comparison),record in contrasts.items():
        for metric in ("nll","f1"):
            if comparison=="switch_base_only":
                diff=float(values[group,"tiny",budget,"original"][metric])-float(values[group,"lr",budget,"original"][metric])
            elif comparison=="refit_policy_only":
                diff=float(values[group,"tiny",budget,"matched"][metric])-float(values[group,"tiny",budget,"original"][metric])
            elif comparison=="both_vs_original":
                diff=float(values[group,"tiny",budget,"matched"][metric])-float(values[group,"lr",budget,"original"][metric])
            else:
                model="tiny" if comparison.startswith("tiny") else "lr"
                pred="matched" if model=="tiny" else "original"
                control=comparison.split("_vs_")[1]
                other={"active":"strain_active","strain":"strain_abs","random":"random","no_refinement":pred}[control]
                c="0" if control=="no_refinement" else budget
                diff=float(values[group,model,budget,pred][metric])-float(values[group,model,c,other][metric])
            match(record[metric],diff)
    trows=rows("timing")
    assert len(trows)==45
    for r in trows:
        raw=job(int(r["seed"]),"latency")["rows"]
        base=next(t["wall_s"] for t in raw if t["branch"]=="full")
        z=next(t for t in raw if t["branch"]==r["branch"] and t["budget"]==r["budget"])
        k=int(r["calls"])
        assert k==z["calls"]==round({"0":0,"20":.2,"33":1/3,"50":.5,"100":1.}[r["budget"]]*36*2048)
        match(r["speedup"],base/z["wall_s"])
        match(r["wall_s"],z["wall_s"])
    for f in ("f1","nll"):
        match(max(abs(float(r["d"+f])) for r in trows),result["max_stream_"+f+"_diff"])
    # Independent account of the post-hoc all-fine comparison and the two-run resource audit.
    with (R/"additional/tiny_vs_full.csv").open(encoding="utf8",newline="") as f:
        extra=list(csv.DictReader(f))
    assert len(extra)==8
    for item in extra:
        group=item["group"]
        for metric in ("f1","nll"):
            a=values[group,"tiny",item["budget"],"matched"]
            b=values[group,"tiny","100","matched"]
            match(item[metric+"_diff"],float(a[metric])-float(b[metric]))
    account=read("additional/audit.json")
    with (R/"additional/efficiency.csv").open(encoding="utf8",newline="") as f:
        phases=list(csv.DictReader(f))
    assert len(phases)==len(PHASES)+len(primary.PHASES)
    gpu_s=0.
    holds=0
    for item in phases:
        name=item["phase"]
        run=(read if name in PHASES else primary.read)(name+"/queue.json")
        ss=sum(v["seconds"] for v in run["leases"] if v["kind"]=="release")
        match(ss,item["lease_seconds"])
        assert int(item["completed"])==sum(v["status"]=="done" for v in run["jobs"])
        gpu_s+=ss
        holds+=int(item["leased_workers"])
    match(gpu_s,account["gpu_seconds"])
    assert holds==account["lease_count"]==65 and account["checked_files"]==70
    print(f"PASS paired material panel, 256 x 2, 700 seed rows, 45 timings, leases={leases}, GPU h={seconds/3600:.5f}")


if __name__=="__main__":
    main()
