"""Stage only the FT24 experiment sources and registered documents. No environmental files."""
import hashlib,io,json,sys,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
def pack(folder):
    files={p.name:p.read_bytes().replace(b"\r\n",b"\n") for p in HERE.glob("*.py")
           if p.name not in ("pack24.py","verify24.py","analyze24.py","report24.py","visual24.py","package24.py")}
    for name in ("protocol","design","confirmation"):
        p=HERE.parents[2]/f"docs/FT24-{name}.md"
        if p.exists():
            files[p.name]=p.read_bytes().replace(b"\r\n",b"\n")
    digest=lambda b:hashlib.sha256(b).hexdigest()
    files["manifest.json"]=(json.dumps({k:digest(b) for k,b in files.items()},sort_keys=True,indent=2)+"\n").encode()
    rev=digest(files["manifest.json"])[:16]
    path=Path(folder)/f"e-{rev}.tgz"
    if not path.exists():
        with tarfile.open(path,"x:gz") as tar:
            for n,b in sorted(files.items()):
                item=tarfile.TarInfo(n)
                item.size=len(b)
                tar.addfile(item,io.BytesIO(b))
    print(rev,digest(path.read_bytes()))
if __name__=="__main__":
    pack(sys.argv[1])
