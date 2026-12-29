"""Versioned test harness, copying the registered scheduler only."""
from pathlib import Path
import io,json,sys,tarfile,hashlib

def pack(folder):
    here=Path(__file__).resolve().parent
    files=[here/k for k in ("tasks24.py","catalog.py","ft24.py","names24.py","showcase.py") if (here/k).is_file()]
    files.extend(here.parent/k for k in ("worker24.py","pool24.py","env24.py"))
    files.append(here.parents[3]/"docs/FT24-catalog.md")
    data={p.name:p.read_bytes().replace(b"\r\n",b"\n") for p in files}
    sha=lambda b:hashlib.sha256(b).hexdigest()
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
