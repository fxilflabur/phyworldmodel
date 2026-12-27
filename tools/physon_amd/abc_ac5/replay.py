"""Print the successful phase commands without running them, contacting hosts or mutating data."""
import argparse
from pathlib import Path
import json,shlex
from analysis_shared import load

ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/"results"/"abc_ac5"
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
        if phase=="j-bridge":result.append("# Install C5 release weights and the verified world44.npz before this phase.")
        if phase=="j-cal":result.append("# Install A5 planning weights and the verified a-receipt.json.")
        if phase in ("a-dry2","c-sample"):result.append("# Complete the read-only handoff step before sealing the test set.")
        jobs=",".join(f"{j['arm']}:{j['seed']}:{j['est']}" for j in q["jobs"])
        # The dynamic launcher records 'added' even when no extra slot opens.
        runner="src/scale.py" if "added" in q else "src/launch.py"
        if runner.endswith("scale.py"):assert "scale.py" in q["sources"]
        tokens=["python","-Bu",runner,"--phase",phase,"--jobs",jobs,"--slots",str(q["workers"])]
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
