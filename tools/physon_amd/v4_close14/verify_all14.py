"""One offline audit for the original and replication panels and both portable CPU/GPU interfaces."""
import argparse
import sys
import subprocess
import json
import os
from pathlib import Path

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
KITS=SRC.parent/"v4_fusekit"
sys.path.insert(0,str(KITS))
from verify_kit14 import (K,W,primary,isolated,compare_zip,examples,accounting,read,sha,check_files)
C=TOP/"results/amd_v04_close14"
B=TOP/"results/amd_v04_refine"


def check_release(folder):
    old,original=primary()
    pkg=read(C/"package.json")
    options=pkg["index"]
    assert pkg["previous"]==old["sha"] and pkg["program"]==sha(SRC/"extend14.py")
    assert options["seal"]==sha(B/"lock.json") and options["parent"]==sha(W/"lock.json")
    assert options["options"]==read(B/"lock.json")["settings"]
    extra=options["files"]
    assert extra=={"manifest.json":old["manifest"],"model/adjust14.py":sha(SRC.parent/"v4_refine/adjust14.py"),
                   "refined14.py":sha(SRC/"refined14.py"),"CONTROLS.txt":sha(SRC/"CONTROLS.txt")}
    files={**old["meta"]["files"],**extra,"controls.json":pkg["manifest"]}
    assert len(files)==430
    outputs=read(C/"examples.json")
    assert outputs["previous"]==original["sha"] and outputs["package"]==pkg["sha"]
    assert outputs["script"]==sha(SRC/"join14.py")
    fields,more=isolated(C,SRC,pkg,outputs,"qa","check_add.py")
    assert len(fields)==7 and sum(fields.values())==104 and len(more)==13
    paths={**original["files"],**more}
    assert paths==outputs["files"] and len(paths)==47
    portable=read(C/"portable.json")
    timing=read(C/"timing.json")
    assert portable["program"]==sha(SRC/"portable14.py") and portable["package"]==pkg["sha"]
    assert timing["program"]==sha(SRC/"timing14.py") and timing["baseline"]==sha(C/"portable.json")
    cpu=portable["items"]
    assert set(cpu)=={k for k in paths if not k.endswith("_reference.npz")}
    assert len(cpu)==41 and sum(v["events"] for v in cpu.values())==11
    assert not any(v["end_changes"] or v["violations"] for v in cpu.values())
    changes=[]
    for name,t in timing["records"].items():
        assert len(t["event_differences"])==cpu[name]["events"]
        if name.startswith("ft14_"):
            assert t["cpu"]==t["gpu"] and not t["changed_steps"]
        changes.extend(abs(e["cpu"]-e["gpu"]) for e in t["event_differences"])
    assert sorted(changes)==[1]*10+[10]
    if folder is not None:
        compare_zip(folder,pkg,"physon-fusion",files)
        compare_zip(folder,outputs,"replays",paths)
        if (folder/old["name"]).exists():
            compare_zip(folder,old,"physon-fusion",{**old["meta"]["files"],"manifest.json":old["manifest"]})
        if (folder/original["name"]).exists():
            compare_zip(folder,original,"replays",original["files"])
        assert read(folder/"physon-fusion/manifest.json")==old["meta"]
        assert read(folder/"physon-fusion/controls.json")==options
        examples(folder,paths)
    return pkg,outputs


def ledger():
    def peak(q):
        return max(sum(k["started"]<=j["started"]<k["finished"] for k in q["jobs"]) for j in q["jobs"])
    total=accounting((("fusion",W),("fusekit",K),("refine",B),("close14",C)))
    assert total["nonzero"]==7 and total["leases"]==79 and total["steps"]==56885248 and total["rollouts"]==379904
    files=size=independent=worlds=0
    details={}
    for label,r in (("main",W),("recheck",B)):
        inv=read(r/"tables/inventory.json")
        size+=inv["bytes"]
        files+=len(inv["files"])
        panel=read(r/"panel.json")
        independent+=panel["independent"]
        worlds+=panel["worlds"]
        phases={}
        for phase in (("base","fit","new","score") if r==W else ("choose","new","score")):
            q=read(r/phase/"queue.json")
            use=sum(e["seconds"] for e in q["leases"] if e["kind"]=="release")
            phases[phase]=dict(jobs=len(q["jobs"]),workers=q["workers"],peak=peak(q),hours=use/3600,
                         cards=sorted(set(j["slot"] for j in q["jobs"])),wall_s=q["wall_s"])
            if phase=="score":
                phases[phase]["rate_per_gpu_hour"]=read(r/"tables/summary.json")["trajectories"]*3600/use
        details[label]=phases
    assert files==342 and independent==2688 and worlds==5376
    return dict(total,independent=independent,worlds=worlds,inventory=dict(files=files,bytes=size),phases=details,
                fields=346,comparison_paths=25,illustrations=41,violations=0,prior="fc04ca01430a96a2dfe5a4662d58c81de7bf9f88")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path)
    p.add_argument("--tests",action="store_true")
    p.add_argument("--create-ledger",action="store_true")
    a=p.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Verification requires assertions")
    folder=a.archive.resolve(strict=True) if a.archive else None
    check_release(folder)
    total=ledger()
    if a.create_ledger:
        with (C/"ledger.json").open("x",encoding="utf8",newline="\n") as stream:
            json.dump(total,stream,indent=2,sort_keys=True,allow_nan=False)
            stream.write("\n")
        print("NEW LEDGER",total)
        return
    assert total==read(C/"ledger.json")
    count=check_files(K,KITS)+check_files(C,SRC)
    print("PASS",count,"release records, 25 isolated paths, 346 fields and 41 independent demonstrations",flush=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    def run(name,*args):
        subprocess.run([sys.executable,"-B","-X","utf8",str(SRC.parent/name),*args],check=True,env=env,cwd=TOP)
    run("v4_fusion/verify_fusion.py")
    run("v4_refine/verify_recheck.py")
    run("v4_fusekit/build14.py","--check",*(["--archive",str(folder)] if folder else []))
    if a.tests:
        run("v4_close14/test_streams14.py")
    print("PASS FT11 through FT14",total["rollouts"],"physical rollouts,",total["steps"],"steps,",total["hours"],"GPU hours")


if __name__=="__main__":
    main()
