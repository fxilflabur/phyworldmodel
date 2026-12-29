"""FT25M detached source bundle. Does not alter the primary experiment."""
from pathlib import Path
import hashlib
import io,json,sys,tarfile
HERE = Path(__file__).resolve().parent
digest = lambda x:hashlib.sha256(x).hexdigest()


def sources():
    paths = [p for p in HERE.iterdir() if p.suffix in (".py",".sh") and p.name!="stage_m.py"]
    paths.extend(HERE.parent/name for name in ("transfer25.py","model25.py","predict25.py","score25.py","diagnostics/bridge25.py"))
    paths.append(HERE.parents[3]/"docs/FT25M-protocol.md")
    data = {p.name:p.read_bytes().replace(b"\r\n",b"\n") for p in paths}
    rows = {k:digest(b) for k,b in sorted(data.items())}
    data["multi.json"] = (json.dumps(rows,sort_keys=True,indent=2)+"\n").encode()
    return data


def build(output):
    items = sources()
    tag = digest(items["multi.json"])[:16]
    path = output/(tag+".tar.gz")
    if not path.exists():
        with tarfile.open(path,"x:gz") as out:
            for name,payload in sorted(items.items()):
                q = tarfile.TarInfo(name)
                q.size = len(payload)
                out.addfile(q,io.BytesIO(payload))
    print(tag,digest(path.read_bytes()))


if __name__=="__main__":
    build(Path(sys.argv[1]))
