"""Package only named research sources and the two pre-registered parent functions."""
import ast, io, hashlib, tarfile, json, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent


def stage(out):
    parent=HERE.parent/"v4_field/families.py"
    raw=parent.read_text(encoding="utf8")
    functions=[ast.get_source_segment(raw,f) for f in ast.parse(raw).body
               if isinstance(f,ast.FunctionDef) and f.name in ("heterogeneity","flexure")]
    assert len(functions)==2
    files={p.name:p.read_bytes().replace(b"\r\n",b"\n") for p in HERE.iterdir()
           if p.is_file() and p.suffix in (".py",".sh") and p.name!="stage.py"}
    files["generators.py"]=("import numpy as np\nfrom bodies10 import rotation\n\n"+"\n\n".join(functions)+"\n").encode()
    prev=(HERE.parent/"v3_p2/training.py").read_text(encoding="utf8")
    step=next(ast.get_source_segment(prev,f) for f in ast.parse(prev).body if isinstance(f,ast.ClassDef) and f.name=="Step")
    files["trainer_step.py"]=("import torch, numpy as np\n\n"+step+"\n").encode()
    for label in ("protocol","design","sampling"):
        files[label+".md"]=(HERE.parents[2]/f"docs/FT21-23-{label}.md").read_bytes().replace(b"\r\n",b"\n")
    hashes={k:hashlib.sha256(v).hexdigest() for k,v in sorted(files.items())}
    files["sources.json"]=(json.dumps(hashes,indent=2,sort_keys=True)+"\n").encode()
    tag=hashlib.sha256(files["sources.json"]).hexdigest()[:16]
    out=Path(out)/f"src-{tag}.tgz"
    if not out.exists():
        with tarfile.open(out,"x:gz") as bundle:
            for k,v in sorted(files.items()):
                data=tarfile.TarInfo(k)
                data.size=len(v)
                data.mtime=0
                bundle.addfile(data,io.BytesIO(v))
    print(tag,hashlib.sha256(out.read_bytes()).hexdigest(),out.stat().st_size)


if __name__=="__main__":
    stage(sys.argv[1])
