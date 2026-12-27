"""Check the independent cold start against the already recorded paired fork on CPU."""
import argparse,tarfile,json,hashlib
from datetime import datetime
from pathlib import Path
import numpy as np

SRC=Path(__file__).resolve().parent
RESULTS=SRC.parents[2]/"results"
DIRECT=RESULTS/"abc_ac5_delivery"/"consumer"
CHECKSUM="a19880e3421330d73322da3d60427fd69ca925a8c00b86fa1fa7927da0ddb562"


def read(f):return json.loads(f.read_text(encoding="utf8"))
def h(b):return hashlib.sha256(b).hexdigest()


def check(archive=None):
    results=read(DIRECT/"result.json")
    receipt=read(RESULTS/"abc_ac5/records/c-receipt.json")
    original=read(RESULTS/"abc_ac5/records/j-bridge/bridge_101.json")["result"]
    assert results["sample"]==receipt["example"]==original["source"]
    assert results["release"]==receipt["mainline"]==original["mainline"]
    assert results["parent"]==original["root"] and results["posterior"]==original["posterior"]
    assert results["batch"]==8 and results["step"]==44 and results["work_units"]==48
    assert set(results["sources"])=={"trial.py","world.py","continue44.py","branches.py"}
    for name,digest in results["sources"].items():
        assert h((SRC/name).read_bytes())==digest,name
    for branch in ("weak","strong"):
        rows=results["continuations"][branch]
        for key,kind in (("oblique","coast"),("shear","augment"),("bend","brake")):
            obs,old=rows[key],original["verification"][branch][key]
            assert obs["then"]==kind
            assert all(obs[k]==old[k] for k in ("after44","additional","response"))
            assert np.isfinite(obs["residual"]) and 0<=obs["residual"]<=2.e-5
            v=np.asarray(obs["per_case"])
            assert v.shape==(8,15) and np.isfinite(v).all()
            assert np.allclose(v.mean(axis=0),old["response"],atol=1.e-12,rtol=0.)
            # Feature 13 counts target edges. The ledger spans the target AND impactor.
            full=obs["after44"]+obs["additional"]
            assert np.array_equal(v[:,13],np.rint(v[:,13])) and full>=int(v[:,13].sum())
            if key!="oblique":assert full==int(v[:,13].sum())
            if branch=="weak":
                demo=original["example"][key]
                pairs=zip(demo["edges"],demo["onset"])
                hits=[a for (a,b),s in pairs if 0<s<=160]
                on_target=sum(a<demo["target"] for a in hits)
                assert on_target==int(v[0,13])
                assert full-int(v[:,13].sum())>=len(hits)-on_target
    rec=DIRECT/"state/j-coldstart"
    a,b,c=[read(rec/(key+".json")) for key in ("request","lock","release")]
    assert datetime.fromisoformat(a["at"])<=datetime.fromisoformat(b["at"])<datetime.fromisoformat(c["at"])
    assert b["gpu"]==c["gpu"] and c["code"]==0 and c["seconds"]>0
    assert a["cmd"][2]=="continue44.py" and a["cmd"][3:]==["--release","physon-transfer","--state","world44.npz","--out","result.json"]
    for before in (b["before"],b["after"]):
        assert before["uuid"]==b["uuid"] and not before["reserved"] and not before["process"]
        assert before["memory"]<512 and before["load"]<=10
    assert read(rec/"samples.json")
    if archive:
        assert h(archive.read_bytes())==CHECKSUM
        with tarfile.open(archive,"r:gz") as src:
            for f in DIRECT.rglob("*.json"):
                assert src.extractfile(f.relative_to(DIRECT).as_posix()).read()==f.read_bytes()
            for name,digest in results["sources"].items():assert h(src.extractfile(name).read())==digest
    print("PASS 48 cold continuations, six groups, 90 response means, all aggregate event counts and device receipt.")


if __name__=="__main__":
    assert __debug__
    q=argparse.ArgumentParser()
    q.add_argument("--archive",type=Path)
    check(q.parse_args().archive)
