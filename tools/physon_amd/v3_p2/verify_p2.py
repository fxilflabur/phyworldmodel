"""Read-only P2 artifact checks. No torch, GPU, network or raw labels needed."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[3]
SRC=Path(__file__).resolve().parent
R=ROOT/"results"/"amd_v03_p2"
A=R/"analysis"
SEEDS=range(42,47)
N_BUDGET={"0":0,"10":4435,"20":8870,"33":14784,"50":22176,"75":33264,"100":44352}
PHASES=("a-bench","a-fit","fine-bench","fine-bench-r1","fm-bench","fm-fit","fm-resume",
        "p-bench","p-fit","test-first","test-rest")


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def manifest(p):
    seen=set()
    for line in p.read_text(encoding="utf8").splitlines():
        h,name=line.split("  ",1)
        f=(ROOT/name).resolve()
        assert f.is_relative_to(ROOT.resolve()) and f.is_file() and f not in seen
        assert sha(f)==h,name
        seen.add(f)
    return seen


def read(f):
    return json.loads((R/f).read_text(encoding="utf8"))


def rows(f):
    with (A/(f+".csv")).open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def match(x,y,tol=1e-10):
    assert math.isclose(float(x),float(y),rel_tol=tol,abs_tol=tol),(x,y)


def jobs():
    q={p:read(p+"/queue.json") for p in PHASES}
    gpu_secs=0.
    leases=0
    good=set()
    for name,v in q.items():
        assert v["phase"]==name and v["astra_calls"]==0 and v["wall_s"]>0
        assert len(v["leases"])==2*v["workers"]
        seen=set()
        for worker,code in v["codes"].items():
            lk,rl=sorted([d for d in v["leases"] if d["worker"]==worker],key=lambda x:x["kind"])
            assert (lk["kind"],rl["kind"])==("lock","release")
            assert lk["gpu"]==rl["gpu"] and lk["gpu"] not in seen
            seen.add(lk["gpu"])
            assert rl["code"]==code and rl["seconds"]>0 and lk["at"]<rl["at"]
            for when in ("before","after"):
                z=lk[when]
                assert z["uuid"]==lk["uuid"] and z["memory"]<512 and z["load"]<=10
                assert not z["process"] and not z["reserved"]
            if lk["gpu"] not in v["eligible"] and code==0:
                check=read(name+"/"+worker+"_recheck.json")
                assert len(check["samples"])==2 and all(z["uuid"]==lk["uuid"] and not z["process"] and not z["reserved"] for z in check["samples"])
            gpu_secs+=rl["seconds"]
            leases+=1
        failed=name in ("fine-bench","fine-bench-r1","fm-fit")
        assert all((c!=0)==failed for c in v["codes"].values())
        if failed:
            continue
        for j in v["jobs"]:
            assert j["status"]=="done" and j["name"] not in good
            good.add(j["name"])
            rec=read(name+"/"+j["name"]+".json")
            assert rec["job"]==j["name"] and rec["slot"]==j["slot"] and rec["elapsed"]>0
    assert len(good)==49,len(good)
    assert sum(j["status"]=="failed" for j in q["fm-fit"]["jobs"])==8
    assert q["fine-bench"]["jobs"][0]["status"]=="pending"
    assert q["fine-bench-r1"]["jobs"][0]["status"]=="failed"
    lock=read("seal.json")
    assert len(lock["artifacts"])==55 and len(lock["contexts"])==5
    for stage in ("test-first","test-rest"):
        assert datetime.fromisoformat(lock["at"])<datetime.fromisoformat(q[stage]["registered"])
        for name,h in q[stage]["sources"].items():
            assert sha((SRC if name.endswith(".py") else ROOT/"docs")/name)==h,name
    n_recovered=0
    for s in SEEDS:
        for arm,phase in (("AP","a-fit"),("A1","a-fit"),("AM","a-fit"),("FC","fm-resume"),("FL","fm-resume"),("motion","fm-resume"),("policy","p-fit")):
            r=read(f"{phase}/{arm}_{s}.json")["result"]
            candidates={"motion_"+k:x for k,x in r.items()} if arm=="motion" else {arm:r}
            for tag,entry in candidates.items():
                assert entry["weights_sha"]==lock["artifacts"][f"{tag}_{s}.pt"]
                if "recovered_from" in entry:
                    n_recovered+=1
                    match(entry["recheck_dev_pr"],max(v[1] for v in entry["dev_history"]),.0001)
    assert n_recovered==8
    return leases,gpu_secs


def main(check_hashes=True):
    if not __debug__:
        raise RuntimeError("Assertions required")
    hashes=manifest(R/"SHA256SUMS") if check_hashes else set()
    if check_hashes:
        expected={p.resolve() for p in R.rglob("*") if p.is_file() and p.name!="SHA256SUMS" and "extension" not in p.parts}
        assert expected<=hashes,expected-hashes
    leases,gpus=jobs()
    dataset=read("dataset.json")
    assert dataset["perturbation_tests"]==30 and dataset["scene_count"]==1024
    assert dataset["ids"]==dict(fit=[0,608],policy=[608,716],dev=[716,793],cal=[793,870],test=[870,1024])
    assert dataset["p1_sha256"]==json.loads((R.parent/"amd_v03_p1/supplement.json").read_text(encoding="utf8"))["processed"]["p1_fine_patches.pt"]
    report=read("analysis/summary.json")
    assert report["protocol"]==sha(ROOT/"docs/PROTOCOL-v0.3-P2.md")
    assert report["resamples"]==10000 and report["n_scenes"]==154 and report["seeds"]==list(SEEDS)
    def ev(s,task="evaluate"):
        phase="test-first" if s==42 else "test-rest"
        return read(f"{phase}/{task}_{s}.json")["result"]
    for fname,src,metrics in [("dynamics","coarse",["position","com_velocity"]),("motion","motion",["node","macro","mismatch"])]:
        for row in rows(fname):
            i=[1,4,8,16].index(int(row["step"]))
            j=metrics.index(row["metric"])
            values=[ev(s)[src][row["model"]][i][j] for s in SEEDS]
            # GPU summaries use float32 means, bootstrap summaries use float64.
            assert math.isclose(statistics.mean(values),float(row["mean"]),rel_tol=8e-5,abs_tol=1e-9),row
    primary=[r for r in rows("dynamics_paired") if r["left"]=="AP" and r["right"]=="A1" and r["step"] in ("8","16")]
    assert len(primary)==4
    for r in rows("dynamics_paired"):
        points=[float(x["mean"]) for k in ("left","right") for x in rows("dynamics") if x["model"]==r[k] and x["step"]==r["step"] and x["metric"]==r["metric"]]
        match(points[0]-points[1],r["mean"])
    macro=[r for r in rows("motion_paired") if r["left"]=="coupled" and r["right"]=="constant" and r["metric"]=="macro"]
    assert len(macro)==4 and max(abs(float(r["mean"])) for r in macro)<=1e-6
    seed={(r["budget"],r["policy"],int(r["seed"])):r for r in rows("selection_seeds")}
    assert len(seed)==7*7*5
    table={(r["budget"],r["policy"]):r for r in rows("selection")}
    assert len(table)==49
    for (budget,name),r in table.items():
        assert int(r["patches"])==N_BUDGET[budget]
        for field in ("f1","nll"):
            match(r[field],statistics.mean(float(seed[budget,name,s][field]) for s in SEEDS))
            assert float(r[field+"_lo"])<=float(r[field])<=float(r[field+"_hi"])
            if budget in ("0","100"):
                match(r[field],table[budget,"learned"][field])
        assert float(r["nll"])+1.e-10>=float(table[budget,"oracle"]["nll"])
    pairs=[r for r in rows("selection_paired") if int(r["required"])]
    assert {(r["budget"],r["vs"]) for r in pairs}=={(b,m) for b in ("20","33","50") for m in ("strain_active","strain_abs","random")}
    passed=0
    for r in pairs:
        k,b=r["budget"],r["vs"]
        def delta(s,field):
            return float(seed[k,"learned",s][field])-float(seed[k,b,s][field])
        both=sum(delta(s,"nll")<0 and delta(s,"f1")>0 for s in SEEDS)
        assert both==int(r["joint_wins"])
        for metric in ("nll","f1"):
            match(r[metric],statistics.mean(delta(s,metric) for s in SEEDS))
        ok=both>=4 and float(r["nll_hi"])<0 and float(r["f1_lo"])>0
        assert int(r["passed"])==int(ok)
        passed+=ok
    for j,r in enumerate(rows("timing")):
        k=r["budget"]
        actual=[ev(s,"measure")["times"][str(j)] for s in SEEDS]
        assert all(t["calls"]==N_BUDGET[k] and t["n"]==1232 for t in actual)
        match(r["median_seconds"],statistics.median(t["wall_s"] for t in actual))
        match(r["median_ratio"],statistics.median(ev(s,"measure")["times"]["6"]["wall_s"]/t["wall_s"] for s,t in zip(SEEDS,actual)))
        match(r["delta_f1"],statistics.mean(v["f1"] for v in actual)-float(table[k,"learned"]["f1"]))
    a_ok=all(float(r["hi"])<0 for r in primary) and report["max_macro_delta"]<=1e-6
    b_ok=passed==9
    assert a_ok==report["A_pass"] and b_ok==report["B_pass"] and report["B_pass_count"]==passed
    assert report["verdict"]==("RELEASE_TO_P3" if a_ok and b_ok else "STOP")
    print(f'P2 checks OK, files={len(hashes)}, leases={leases}, GPU h={gpus/3600:.5f}, A={a_ok}, B={passed}/9, verdict={report["verdict"]}')


if __name__=="__main__":
    main()
