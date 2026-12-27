"""Print the successful phase commands without running them, contacting hosts or mutating data."""
import argparse
from pathlib import Path
import json,shlex
from analysis_shared import load

ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/"results"/"abc_ac4"
DELIVERY=SOURCE.with_name(SOURCE.name+"_delivery")


def script():
    runtime=load(SOURCE/"budget.json")
    package=load(DELIVERY/"manifest.json")
    sealed=load(SOURCE/"records/lock.json")
    phases=package["phases"]
    ready=False
    result=[]
    for item in runtime["phases"]:
        phase=item["phase"]
        version=phases[phase][0]
        q=load(SOURCE/"records"/phase/"queue.json")
        if item["nonzero"]:
            result.append("# "+phase+" failed in "+version+" (preserved, skip replay)")
            continue
        assert q["workers"]>0 and all(j["status"]=="done" for j in q["jobs"])
        if not ready and q["registered"]>sealed["at"]:
            assert version==package["version"]
            result.append("# Seal in "+version+" before the first holdout. Run: python -B src/scoring.py")
            ready=True
        if phase=="j-price2":result.append("# First verify inherited C4 weights and geometry tables and records/receipt.json according to the protocol.")
        if phase=="c-cal":result.append("# First seal the v03 C4 release after c-fit.")
        jobs=",".join(f"{j['arm']}:{j['seed']}:{j['est']}" for j in q["jobs"])
        tokens=["python","-Bu","src/launch.py","--phase",phase,"--jobs",jobs,"--slots",str(q["workers"])]
        assert not q["graph"]
        result.append("# "+version+"    "+phase+"    "+str(len(q["jobs"]))+" jobs")
        result.append(shlex.join(tokens))
    assert ready and len(runtime["phases"])==len(phases)
    return result


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    a=arg.parse_args()
    result=script()
    print("Validated phase plan",len(result)) if a.check else print("\n".join(result))
