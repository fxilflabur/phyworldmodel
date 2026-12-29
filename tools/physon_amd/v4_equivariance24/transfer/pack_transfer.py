"""Seal only the FT24-to-FT25M comparison and the existing scheduler, without repacking either model."""
from pathlib import Path
import io,json,sys,tarfile,hashlib

def pack(folder):
    here=Path(__file__).resolve().parent
    files=[here/"tasks24.py",here.parents[3]/"docs/FT24-transfer.md"]
    files.extend(here.parent/k for k in ("worker24.py","pool24.py","env24.py"))
    sha=lambda b:hashlib.sha256(b).hexdigest()
    data={p.name:p.read_bytes().replace(b"\r\n",b"\n") for p in files}
    data["manifest.json"]=(json.dumps({k:sha(v) for k,v in data.items()},indent=2,sort_keys=True)+"\n").encode()
    tag=sha(data["manifest.json"])[:16]
    path=Path(folder)/f"e-{tag}.tgz"
    if not path.exists():
        with tarfile.open(path,"x:gz") as tar:
            for k,v in data.items():
                item=tarfile.TarInfo(k)
                item.size=len(v)
                tar.addfile(item,io.BytesIO(v))
    print(tag,sha(path.read_bytes()))

if __name__=="__main__":
    pack(sys.argv[1])
