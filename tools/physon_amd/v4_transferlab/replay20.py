from pathlib import Path
import os
import hashlib
import zipfile
import numpy as np
from gate32 import R,W,S,read,digest
from package20 import save


def main():
    pkg=read(R/"package.json")
    assert digest(S/pkg["name"])==pkg["sha"]
    files={}
    for s in ("A","B","V","P"):
        q=read(R/f"qa/kit{s}_101.json")["result"]
        assert q["isolated"] and q["package"]==pkg["sha"] and all(all(r.values()) for r in q["fields"].values())
        for key,h in q["examples"].items():
            f=W/"demo"/key
            assert f.is_file() and key not in files and digest(f)==h
            with np.load(f,allow_pickle=False) as z:
                if "violations" in z:
                    assert not z["violations"].any() and np.isfinite(z["x"]).all()
            files[key]=h
    assert len(files)==36
    target=S/"physon-ft18-20-replays.zip"
    parent=Path(os.environ["ARCH"])/"physon-ft15-17-replays.zip"
    assert digest(parent)=="06287fea80b278730a7e8f46c61c0bfd6825b1b7e88bd6459cfdba4a450ba9c7"
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_STORED) as out:
        for k in sorted(files):
            out.write(W/"demo"/k,"replays/"+k)
        for k,h in pkg["sample"]["references"].items():
            assert digest(W/k)==h
            out.write(W/k,"replays/"+k)
            files[k]=h
        with zipfile.ZipFile(parent) as z:
            sample=z.read("replays/sheet_reference.npz")
        files["sheet_reference.npz"]=hashlib.sha256(sample).hexdigest()
        out.writestr("replays/sheet_reference.npz",sample)
    with zipfile.ZipFile(target) as z:
        assert len(files)==len(z.namelist())==49 and z.testzip() is None
        for name,h in files.items():
            assert hashlib.sha256(z.read("replays/"+name)).hexdigest()==h
    save(R/"examples.json",dict(files=files,name=target.name,sha=digest(target),size=target.stat().st_size,
                                package=pkg["sha"],script=digest(Path(__file__))))
    (R/"tables").mkdir()
    save(R/"tables/summary.json",dict(trajectories=0,substeps=0,stage="release",illustrations=36))
    print("READY",target.stat().st_size,digest(target))


if __name__=="__main__":
    main()
