"""Build a minimal disjoint deployment archive, independent of working directory."""
import argparse, hashlib, io, tarfile
from pathlib import Path

def build(out):
    d=Path(__file__).resolve().parent
    root=d.parents[2]
    inputs={"src/downstream.py":d/"downstream.py"}
    for name in ("trial.py","world.py","materials.py","apparatus.py","evidence.py","goals.py","choice.py",
                 "branches.py","planner.py","scene.py","handoff.py","env.sh","analysis_shared.py"):
        inputs["src/"+name]=d.parent/"abc_ac5"/name
    for name in ("common.py","launch.py"):
        inputs["src/"+name]=d.parent/"v3_p2"/name
    name="ABC-AC5-checks.md"
    inputs["protocol/"+name]=root/"docs"/name
    with tarfile.open(out,"x:gz") as arch:
        for name,p in sorted(inputs.items()):
            raw=p.read_bytes()
            t=tarfile.TarInfo(name)
            t.size=len(raw)
            t.mode=0o600
            arch.addfile(t,io.BytesIO(raw))
    print(len(inputs),"files",hashlib.sha256(out.read_bytes()).hexdigest())

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("path",type=Path)
    build(arg.parse_args().path)
