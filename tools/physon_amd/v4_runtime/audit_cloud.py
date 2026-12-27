"""End-of-run evidence check. No accelerator use or model evaluation."""
from pathlib import Path
import hashlib
import os
from datetime import datetime,timezone
import json
from build4 import FT,FS,FW,WS,FV,VS,W,S,SEALED,read,write_json


def file_hash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""):
            h.update(block)
    return h.hexdigest()


def main():
    checked={}
    sizes={}
    def verify(name,f,sha):
        assert name not in checked and f.is_file() and file_hash(f)==sha,name
        checked[name]=sha
        section=name.split("/")[0]
        sizes[section]=sizes.get(section,0)+f.stat().st_size
    for base,storage,prefix,index in ((FT,FS,"ft",0),(FW,WS,"window",1),(FV,VS,"confirm",2)):
        lock=base/"records"/("lock.json" if index==2 else "frozen.json")
        assert file_hash(lock)==SEALED[index]
        q=read(lock)
        for key,h in q["programs"].items():
            assert file_hash(base/key)==h,key
        for name,h in q["weights"].items():
            verify(prefix+"/"+name,storage/"models"/name,h)
        for name,h in q["policies"].items():
            directory=base/"records"
            if index==2:
                directory=directory/"controls-eval"
            assert file_hash(directory/name)==h
    for file,h in read(FT/"records/packed.json")["files"].items():
        verify("features/"+file,FS/"work"/file,h)
    for file,h in read(FV/"records/panel.json")["files"].items():
        verify("cases/"+file,VS/"data"/file,h)
    for j in range(80):
        name=f"paired_{j}"
        q=read(FV/f"records/score/{name}.json")["result"]
        verify(f"scores/{name}.npz",VS/f"stats/{name}.npz",q["stats_sha"])
    assert len(checked)==244
    digest=hashlib.sha256(json.dumps(checked,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    for v in (read(W/"records/package.json")["package"],read(W/"records/package.json")["backup"],read(W/"records/examples.json")):
        assert file_hash(S/v["name"])==v["sha"]
    out=dict(time=datetime.now(timezone.utc).isoformat(),program=file_hash(Path(__file__)),seals=SEALED,
             files=len(checked),inventory_hash=digest,bytes=sizes)
    print(out,flush=True)
    write_json(W/"records/cloud.json",out)


if __name__=="__main__":
    assert __debug__
    main()
