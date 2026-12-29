"""Assemble an independent FT24R snapshot. Do not edit the sealed first stage."""
from pathlib import Path
import hashlib,tarfile,json,sys,io
here=Path(__file__).resolve().parent
primary=here.parent
def pack(folder):
    paths=[p for p in here.glob("*.py") if p.name!="packr24.py"]
    paths.extend(primary/k for k in ("pool24.py","worker24.py","env24.py"))
    paths.extend([primary.parents[2]/"docs"/"FT24-confirmation.md"])
    data={p.name:p.read_bytes().replace(b"\r\n",b"\n") for p in paths}
    sha=lambda b:hashlib.sha256(b).hexdigest()
    data["manifest.json"]=(json.dumps({k:sha(v) for k,v in data.items()},indent=2,sort_keys=True)+"\n").encode()
    tag=sha(data["manifest.json"])[:16]
    path=Path(folder)/f"e-{tag}.tgz"
    if not path.exists():
        with tarfile.open(path,"x:gz") as tar:
            for k,v in sorted(data.items()):
                row=tarfile.TarInfo(k)
                row.size=len(v)
                tar.addfile(row,io.BytesIO(v))
    print(tag,sha(path.read_bytes()))

if __name__=="__main__":
    pack(sys.argv[1])
