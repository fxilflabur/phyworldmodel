"""Detached supplementary run against the still-frozen primary source snapshot."""
import datetime, json, io, sys, tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from verify25 import source_test,ROOT,digest,LOCK,HERE,sources


def stage(out):
    source_test()
    project = HERE.parents[2]
    blob = {}
    for p in (HERE/"diagnostics/isolate25.py",project/"docs/FT25-diagnostics.md"):
        blob[p.name] = p.read_bytes().replace(b"\r\n",b"\n")
    target = ROOT/"diagnostic.json"
    values = dict(main=digest(sources()["sources.json"])[:16],primary_lock=LOCK,panels=dict(base=128,long=128),
                  arms="DEHJKLMNOP",sources={n:digest(b) for n,b in blob.items()},split="stress")
    if not target.exists():
        values["created"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        target.write_bytes((json.dumps(values,sort_keys=True,indent=2)+"\n").encode())
    else:
        stored = json.loads(target.read_text(encoding="utf8"))
        del stored["created"]
        assert values==stored
    blob["diagnostic.json"] = target.read_bytes()
    seal = digest(blob["diagnostic.json"])
    path = out/(seal[:16]+".tar.gz")
    if not path.exists():
        with tarfile.open(path,"x:gz") as f:
            for key,data in blob.items():
                member = tarfile.TarInfo(key)
                member.size = len(data)
                f.addfile(member,io.BytesIO(data))
    print(seal[:16],digest(path.read_bytes()),seal)


if __name__=="__main__":
    stage(Path(sys.argv[1]))
