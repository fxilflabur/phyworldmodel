"""Build a minimal disjoint deployment archive, independent of working directory."""
import argparse, hashlib, io, tarfile
from pathlib import Path

def build(out):
    d=Path(__file__).resolve().parent
    root=d.parents[2]
    inputs={f"src/{p.name}":p for p in d.glob("*.py") if p.name not in ("pack.py","verify.py","report.py","plot.py","independent.py","archive.py","replay.py","review.py")}
    inputs.update({"src/"+n:d.parent/"v3_p2"/n for n in ("launch.py","common.py")})
    inputs["src/pd_reference_v4.py"]=d.parent/"v3_p0"/"pd_reference_v4.py"
    for name in ("analysis_shared.py","fast.py","mechanics.py"):
        inputs["src/"+name]=d.parent/"abc_b2"/name
    inputs["src/env.sh"]=d/"env.sh"
    inputs.update({"protocol/"+p.name:p for p in (root/"docs").glob("ABC-B2R-protocol*.md")})
    assert any(k.startswith("protocol/") for k in inputs)
    assert hashlib.sha256(inputs["src/pd_reference_v4.py"].read_bytes()).hexdigest()=="9c4fa199e7d29336453d9071aaa3b7bfedfd64d2c5ff434830db28e3699adfec"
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
