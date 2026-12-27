from pathlib import Path
import os
import hashlib
import zipfile
import numpy as np
from gate32 import R,W,S,read,digest
from package17 import save


def main():
    pkg=read(R/"package.json")
    assert digest(S/pkg["name"])==pkg["sha"]
    files={}
    for s in (15,16,17):
        q=read(R/f"qa/kit{s}_101.json")["result"]
        assert q["isolated"] and q["package"]==pkg["sha"] and all(all(r.values()) for r in q["fields"].values())
        for key,h in q["examples"].items():
            f=W/"demo"/key
            assert f.is_file() and key not in files and digest(f)==h
            with np.load(f,allow_pickle=False) as z:
                if "violations" in z:
                    assert not z["violations"].any() and np.isfinite(z["x"]).all()
            files[key]=h
    assert len(files)==33
    target=S/"physon-ft15-17-replays.zip"
    parent=Path(os.environ["PUB"])/"physon-ft11-14-replays.zip"
    assert digest(parent)=="11ac7d49ab79502d08826193749e5703bc8db097a552837e3ffbb161317b0a38"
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
        assert len(files)==len(z.namelist())==37 and z.testzip() is None
        for name,h in files.items():
            assert hashlib.sha256(z.read("replays/"+name)).hexdigest()==h
    save(R/"examples.json",dict(files=files,name=target.name,sha=digest(target),size=target.stat().st_size,
                                package=pkg["sha"],script=digest(Path(__file__))))
    (R/"tables").mkdir()
    save(R/"tables/summary.json",dict(trajectories=0,substeps=0,stage="release",illustrations=33))
    print("READY",target.stat().st_size,digest(target))


if __name__=="__main__":
    main()
