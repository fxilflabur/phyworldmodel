"""Send just the recovery code and protocol, locked against the original research version."""
from pathlib import Path
import sys,tarfile,io,hashlib,json
here=Path(__file__).resolve().parent
files={f.name:f.read_bytes().replace(b"\r\n",b"\n") for f in here.glob("*.py") if f.name!="stage_r.py"}
files["protocol_r.md"]=(here.parents[2]/"docs/FT22R-23R-protocol.md").read_bytes().replace(b"\r\n",b"\n")
h=lambda b:hashlib.sha256(b).hexdigest()
files["manifest.json"]=(json.dumps({k:h(v) for k,v in sorted(files.items())},indent=2,sort_keys=True)+"\n").encode()
tag=h(files["manifest.json"])[:16]
out=Path(sys.argv[1])/f"src-{tag}.tgz"
if not out.exists():
    with tarfile.open(out,"x:gz") as tar:
        for k,v in sorted(files.items()):
            info=tarfile.TarInfo(k)
            info.size=len(v)
            tar.addfile(info,io.BytesIO(v))
print(tag,h(out.read_bytes()),out.stat().st_size)
