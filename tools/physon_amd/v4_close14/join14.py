"""Append verified supplement illustrations to the untouched original demonstration set."""
from gate32 import W,R,S,digest,read
from extend14 import PACK,save
from pathlib import Path
import zipfile
import hashlib
import numpy as np


def main():
    a=read(PACK/"records/examples.json")
    b=read(R/"package.json")
    assert digest(S/a["name"])==a["sha"] and digest(S/b["name"])==b["sha"]
    combined=dict(a["files"])
    target=S/"physon-ft11-14-replays.zip"
    for stage in range(11,15):
        row=read(R/f"qa/release{stage}_101.json")["result"]
        assert row["status"]=="PASS" and row["package"]==b["sha"]
        for name,h in row["examples"].items():
            f=W/"demo"/name
            assert name not in combined and digest(f)==h
            with np.load(f,allow_pickle=False) as z:
                assert not z["violations"].any() and np.isfinite(z["x"]).all()
            combined[name]=h
    assert len(combined)==47
    with zipfile.ZipFile(S/a["name"]) as old,zipfile.ZipFile(target,"x",compression=zipfile.ZIP_STORED) as new:
        for name,h in combined.items():
            label="replays/"+name
            data=old.read(label) if name in a["files"] else (W/"demo"/name).read_bytes()
            assert hashlib.sha256(data).hexdigest()==h
            new.writestr(label,data)
    with zipfile.ZipFile(target) as test:
        assert test.testzip() is None and len(test.namelist())==47
    save(R/"examples.json",dict(files=combined,name=target.name,sha=digest(target),size=target.stat().st_size,
              previous=a["sha"],package=b["sha"],script=digest(Path(__file__))))
    (R/"tables").mkdir()
    save(R/"tables/summary.json",dict(trajectories=0,substeps=0,stage="release",illustrations=41))
    print("COMPLETE",target.name,target.stat().st_size,digest(target))


if __name__=="__main__":
    main()
