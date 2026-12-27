"""Independently archived, non-test illustrations and numeric references."""
from pathlib import Path
import hashlib
import zipfile
import json
import os
import numpy as np
from gate32 import R,S,W,digest,read,success
from pack14 import save,OLD


def main():
    package=read(R/"package.json")
    assert digest(S/package["name"])==package["sha"]
    index={}
    paths={}
    for stage in range(11,15):
        result=read(R/f"qa-r1/release{stage}_101.json")["result"]
        assert result["status"]=="PASS" and result["package"]==package["sha"]
        for name,h in result["examples"].items():
            f=W/"demo"/name
            assert name not in index and f.is_file() and digest(f)==h
            with np.load(f,allow_pickle=False) as z:
                assert not z["violations"].any() and np.isfinite(z["x"]).all()
            paths[name]=f
            index[name]=h
    assert len(paths)==28
    for k,d in package["demo"].items():
        ref=W/f"{k}_reference.npz"
        assert digest(ref)==d["hash"]
        paths[ref.name]=ref
        index[ref.name]=d["hash"]
    old=OLD/"physon-ft8-10-examples.zip"
    assert digest(old)=="8b15d909549e2d1a50329c080a02000471d4912ecf026a9bfb29259174d6a664"
    with zipfile.ZipFile(old) as f:
        paper=f.read("examples/paper_ref.npz")
    index["sheet_reference.npz"]=hashlib.sha256(paper).hexdigest()
    target=S/"physon-fusion-examples.zip"
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_STORED) as z:
        for name,f in sorted(paths.items()):
            z.write(f,"replays/"+name)
        z.writestr("replays/sheet_reference.npz",paper)
    with zipfile.ZipFile(target) as z:
        assert not z.testzip() and len(z.namelist())==len(index)==34
        for name,h in index.items():
            assert hashlib.sha256(z.read("replays/"+name)).hexdigest()==h
    save(R/"examples.json",dict(files=index,name=target.name,sha=digest(target),size=target.stat().st_size,
            parent=package["sha"],script=digest(Path(__file__))))
    (R/"tables").mkdir()
    save(R/"tables/summary.json",dict(trajectories=0,substeps=0,stage="export",illustrations=28))
    print("FINAL EXAMPLES",target.stat().st_size,digest(target))


if __name__=="__main__":
    main()
