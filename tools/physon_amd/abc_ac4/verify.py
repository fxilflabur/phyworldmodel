"""Offline verification of ABC_AC4 without starting a training job. Run without -O."""
from pathlib import Path
import argparse, sys, json, hashlib, statistics, gzip, csv, math
from datetime import datetime
import numpy as np
from analysis_shared import digest,load
from decision import evaluate

LINE="j"
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
HERE=ROOT/"results"/"abc_ac4"
R=HERE/"records"
S=HERE/"state"
EXPECTED={"j-price"}


def canonical(o):
    return json.dumps(o,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n"


def code_map():
    refs={"src/"+p.name:p for p in SRC.glob("*.py")}
    refs.update({"src/"+f:SRC.parent/"v3_p2"/f for f in ("launch.py","common.py")})
    originals={"a":("mechanics","fast","commands"),"b":("mechanics","fast","ledger")}
    for f in originals.get(LINE,()):
        refs["src/"+f+".py"]=SRC.parent/("abc_"+LINE+"2")/(f+".py")
    refs["src/env.sh"]=SRC/"env.sh"
    refs["src/pd_reference_v4.py"]=SRC.parent/"v3_p0"/"pd_reference_v4.py"
    for p in (ROOT/"docs").glob("ABC-AC4-protocol*.md"):
        refs["protocol/"+p.name]=p
    return refs


def lease_audit():
    lock=load(R/"lock.json")
    assert lock["stage"]==LINE and lock["seeds"]==list(range(101,109)) and lock["astra_calls"]==0
    files=code_map()
    for name,h in lock["program"].items():
        assert digest(files[name])==h,name
    assert lock["prior"]["archive"]=="d76e7b652dc3c1380a0983e7dad19e8fb37413111c17cce7986a31aaaf80f461"
    summary=[];failed=set();workers=set();weight_map={};peak=0.;physical=0.
    formal={LINE+"-"+name for name in ("confirm","holdout","transfer","checks","audit","twins","stress")}
    for queue in sorted(R.glob("*/queue.json")):
        q=load(queue)
        phase=q["phase"]
        assert queue.parent.name==phase and phase.startswith(LINE+"-") and q["astra_calls"]==0
        assert q["registered"]<q["finished"]
        if phase in formal:
            assert lock["at"]<q["registered"]
            for name,h in q["sources"].items():
                path=("protocol/" if name.endswith(".md") else "src/")+name
                assert lock["program"][path]==h,(name,h)
        ok=sum(j["status"]=="done" for j in q["jobs"])
        if ok!=len(q["jobs"]):
            failed.add(phase)
            assert any(q["codes"].values())
        else:assert not any(q["codes"].values())
        leases=[];sample_count=0;busy=[]
        for worker,code in q["codes"].items():
            assert worker not in workers
            workers.add(worker)
            start=load(S/worker/"lock.json")
            finish=load(S/worker/"release.json")
            sampled=load(S/worker/"samples.json")
            assert finish["gpu"]==start["gpu"] and finish["code"]==code
            assert start["at"]<finish["at"] and finish["seconds"]>0
            for when in ("before","after"):
                info=start[when]
                assert (not info["process"] and not info["reserved"] and info["memory"]<512 and info["load"]<=10
                        and info["uuid"]==start["uuid"])
            sample_count+=len(sampled)
            busy.extend(t[2] for t in sampled)
            leases.append(finish["seconds"])
            for kind,receipt in (("lock",start),("release",finish)):
                assert dict(**receipt,worker=worker,kind=kind) in q["leases"]
        assert q["workers"]==len(leases) and len(q["leases"])==2*len(leases)
        units=0;refs=0;recorded=0;failures=[]
        for j in q["jobs"]:
            if j["status"]!="done":
                failures.append(j.get("error",j["status"]))
                continue
            raw=load(queue.parent/(j["name"]+".json"))
            assert raw["slot"]==j["slot"] and raw["worker"]==j["worker"]
            assert raw["slot"]==load(S/raw["worker"]/"lock.json")["gpu"]
            peak=max(peak,raw["peak_MiB"])
            result=raw["result"]
            units+=result.get("work_units",result.get("benchmark_rollouts",0))
            refs+=result.get("reference_units",0)
            for label in (result,result.get("fork",{})):
                if "table" in label:
                    f=R/"tables"/label["table"]
                    assert digest(f)==label["sha"],str(f)
                    with gzip.open(f,"rt",encoding="utf-8") as stream:
                        assert sum(1 for _ in stream)-1==label["rows"]
                    recorded+=label["rows"]
            if isinstance(result.get("weights"),dict):weight_map.update(result["weights"])
            assert result.get("violations",0)==0
            physical=max(physical,result.get("physics",0.))
            if "audit" in result and isinstance(result["audit"],dict) and LINE=="j":
                for v in result["audit"].values():
                    assert v["exact"] and max(v["delta"].values())<1.e-5
                    assert max(v["physics"])<4.e-6
        summary.append(dict(phase=phase,registered=q["registered"],end=q["finished"],ok=ok,
                            scheduled=len(q["jobs"]),nonzero=sum(bool(i) for i in q["codes"].values()),
                            errors=failures,wall_s=q["wall_s"],workers=q["workers"],gpu_s=sum(leases),
                            work_units=units,extra_references=refs,table_rows=recorded,samples=sample_count,
                            mean_load=statistics.mean(busy) if busy else None))
    assert failed==EXPECTED,(failed,EXPECTED)
    assert weight_map==lock["weights"] and len(weight_map)=={"a":16,"b":0,"c":16,"j":8}[LINE]
    assert lock["prefix"]=={"a":71100000,"b":74100000,"c":77100000,"j":80100000}[LINE]
    assert all(v["end"]<lock["at"] for v in summary if v["phase"] not in formal)
    assert lock["settings"]["bootstrap"]==50000
    assert physical<=32*np.finfo(np.float32).eps
    assert {p.name for p in S.iterdir() if p.is_dir()}==workers
    from parent import EXPECTED as prior
    parent=dict(prior)
    if LINE in ("a","b","c"):
        prev=load(ROOT/"results"/("abc_"+LINE+"3")/"records/lock.json")
        assert all(prev["weights"].get(k,prev["prior"]["inherited"].get(k))==v for k,v in parent.items())
    if LINE=="a":
        for p in (R/"a-bench").glob("parity_*.json"):
            assert load(p)["result"]["checked"]==37
        checks=load(R/"a-size2/size_101.json")["result"]
        assert checks["group"]==7 and all(v["exact"] for v in checks["trials"])
        assert load(R/"a-learn/pilot_101.json")["result"]["causal"]
    if LINE=="b":
        assert load(R/"b-bench/pilot_101.json")["result"]["verified"]
        assert load(R/"b-bench/bench_101.json")["result"]["verified"]
        assert all(load(f)["result"]["verified"] for f in (R/"b-confirm").glob("confirm_*.json"))
    if LINE in ("c","j"):
        f=R/("receipt.json" if LINE=="j" else "release.json")
        receipt=load(f)
        if LINE=="j":
            parent.update(receipt["weights"])
            assert digest(f)==lock["settings"]["receipt"]
        else:
            assert receipt["weights"]==weight_map
            assert all(digest(R/k/"queue.json")==v for k,v in receipt["queues"].items())
            assert all(digest(R/"c-cal"/f"cal_{seed}.json")==h for seed,h in lock["settings"]["cal_hash"].items())
        assert receipt["atlas"]==lock["settings"]["atlas"] and len(receipt["atlas"])==60
        assert receipt["at"]<lock["at"]
        for name in ("apparatus","perception","belief","grip","plate","bank","atlas"):
            assert receipt["program"]["src/"+name+".py"]==lock["program"]["src/"+name+".py"]
    assert parent==lock["prior"]["inherited"]
    return dict(gpu_hours=sum(s["gpu_s"] for s in summary)/3600,workers=len(workers),all_released=True,
                attempts=len(summary),failures=sorted(failed),peak_MiB=peak,physical_max=physical,
                trained_files=len(weight_map),phases=sorted(summary,key=lambda x:x["registered"]),
                calls=0,protocol_sha=digest(R/"lock.json"))


def rounded(v):
    if isinstance(v,dict):return {k:rounded(a) for k,a in v.items()}
    if isinstance(v,list):return [rounded(a) for a in v]
    if isinstance(v,float):return float(format(v,".10g"))
    return v


def check_saved(path,x,save):
    if save:
        with path.open("x",encoding="utf-8",newline="\n") as f:f.write(canonical(x))
    else:
        assert rounded(load(path))==rounded(json.loads(canonical(x))),path


def inventory():
    return "".join(digest(f)+"  "+f.relative_to(HERE).as_posix()+"\n" for f in sorted(HERE.rglob("*"))
                   if f.is_file() and f.name!="SHA256SUMS")


def main():
    if not __debug__:raise RuntimeError("Do not disable assertions")
    arg=argparse.ArgumentParser()
    arg.add_argument("--save",action="store_true")
    args=arg.parse_args()
    ledger=lease_audit()
    print(LINE,ledger["workers"],"leases released",round(ledger["gpu_hours"],5),"GPU h",
          ledger["failures"],"recorded failures")
    result=evaluate(R)
    check_saved(HERE/"budget.json",ledger,args.save)
    check_saved(HERE/"decision.json",result,args.save)
    contents=inventory()
    f=HERE/"SHA256SUMS"
    if args.save:
        with f.open("x",encoding="utf-8",newline="\n") as h:h.write(contents)
    assert contents==f.read_text(encoding="utf-8")
    print("AUDIT PASS",len(contents.splitlines()),"files. Scientific gate:",result["accepted"])


if __name__=="__main__":main()
