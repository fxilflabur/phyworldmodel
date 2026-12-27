"""Check the external research bundle without deserializing model data."""
from pathlib import Path
import argparse
import hashlib
import tarfile
import io
import json
import zipfile
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]/"abc_c2"))
from analysis_shared import digest,load

LINE="c"
ROOT=Path(__file__).resolve().parents[3]
TARGET=ROOT/"results"/("abc_"+LINE+"2r")
DEST=ROOT/"results"/("abc_"+LINE+"2r_delivery")
REV="v03"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def audit(src):
    assert __debug__
    manifest=load(TARGET/"records/lock.json")
    members={}
    snapshots={}
    pretrained=None
    inventory={}
    with tarfile.open(src,"r:gz") as tar:
        for member in tar:
            if member.isdir():continue
            path=Path(member.name)
            assert member.isfile() and ".." not in path.parts and not path.is_absolute()
            assert member.name not in members
            content=tar.extractfile(member).read()
            assert len(content)==member.size
            h=sha(content)
            members[member.name]=dict(bytes=len(content),sha256=h)
            if member.name.startswith("source/"):
                with tarfile.open(fileobj=io.BytesIO(content),mode="r:gz") as arc:
                    snapshots[path.stem]={e.name:sha(arc.extractfile(e).read()) for e in arc if e.isfile()}
            if member.name.startswith("models/"):inventory[path.name]=h
            if member.name=="physon-ft-v0.4.zip":
                assert h==manifest["prior"]["archive"]
                with zipfile.ZipFile(io.BytesIO(content)) as z:
                    pretrained={n:sha(z.read(n)) for n in z.namelist() if not n.endswith("/")}
            if member.name=="physon-ft-v0.4-cuda.zip":
                assert h==manifest["settings"]["accelerator"]["archive"]
    assert inventory==manifest["weights"]
    for f in ("records","state"):
        for p in (TARGET/f).rglob("*"):
            if p.is_file():
                k=p.relative_to(TARGET).as_posix()
                assert members[k]["sha256"]==digest(p),k
    for k,h in manifest["program"].items():
        assert snapshots[REV][k]==h,k
    for seed,h in manifest["prior"]["weights"].items():
        assert pretrained[f"physon-ft/weights/ft2_{seed}.pt"]==h
    for f,h in manifest["prior"]["engine"].items():
        assert pretrained["physon-ft/engine/"+f]==h
    assert pretrained["physon-ft/mesh.npz"]==manifest["prior"]["mesh"]
    # Every launched version, including failed preflights, must have a source snapshot.
    phases={}
    for f in (TARGET/"records").glob("*/queue.json"):
        q=load(f)
        matches=[]
        for name,listing in snapshots.items():
            if all(listing.get(("protocol/" if p.endswith(".md") else "src/")+p)==h for p,h in q["sources"].items()):
                matches.append(name)
        assert matches,f
        phases[q["phase"]]=sorted(matches)
    if LINE=="a":
        demo=load(TARGET/"records/a-demo/demo_101.json")["result"]
        assert members["stats/fourway.npz"]["sha256"]==demo["sha"]
    for fname,h in manifest["prior"]["inherited"].items():
        assert members["inherited/"+fname]["sha256"]==h
    for receipt in (TARGET/"records/c-confirm").glob("confirm_*.json"):
        run=load(receipt)["result"]
        fname="stats/resolution_"+run["split"]+"_"+str(run["offset"])+".npz"
        assert members[fname]["sha256"]==run["sensitivity_hash"]
    return dict(line=LINE,version=REV,base="ad77edd83147b699e4d8f9e6819c455bb2ea9de5",filename=src.name,
                sha256=digest(src),bytes=src.stat().st_size,entries=len(members),weights=len(inventory),
                phases=phases,versions=sorted(snapshots),evidence=digest(TARGET/"SHA256SUMS"),
                cloud="/mnt/sfs_turbo/explorations/projects/physon-abc2-c-r-20261227/backup/lab-final.tgz",parts=members)


def main():
    a=argparse.ArgumentParser()
    a.add_argument("bundle",type=Path)
    a.add_argument("--write",action="store_true")
    args=a.parse_args()
    q=audit(args.bundle)
    f=DEST/"manifest.json"
    if args.write:
        DEST.mkdir(exist_ok=True)
        with f.open("x",encoding="utf-8",newline="\n") as o:
            json.dump(q,o,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)
            o.write("\n")
    assert load(f)==q
    print("BUNDLE PASS",LINE,q["entries"],q["weights"],q["sha256"])


if __name__=="__main__":main()
