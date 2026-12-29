"""Verify positions and new fracture times across the eager CPU and GPU graph executors."""
from pathlib import Path
import json,hashlib,sys
import numpy as np


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def inspect(archive):
    cpu=archive/"eager.npz"
    stored=archive/"matched_positions.npz"
    j=json.loads((archive/"positions.json").read_text(encoding="utf8"))
    original=json.loads((archive/"eager.json").read_text(encoding="utf8"))
    assert digest(stored)==j["sha"] and digest(cpu)==original["sha"]
    x=np.load(cpu,allow_pickle=False)
    y=np.load(stored,allow_pickle=False)
    assert x["x"].shape==y["x"].shape==(601,6,281,3)
    cuts=np.where(y["prior"]&(y["first"]>0),np.rint(y["first"]-160.),0.)
    mismatches=(cuts!=x["first"]).sum(1)
    delta=np.abs(x["x"]-y["x"]).max((0,2,3))
    assert np.all(mismatches==0) and np.max(delta)<.0005
    assert original["counts"]==j["counts"]==[109,296,336,290,347,284]
    assert j["outside"]==[0,52,0,50,0,50]
    assert np.all(y["x"][0]==y["x"][0,:1])
    assert np.array_equal(y["prior"][0::2],np.ones_like(y["prior"][0::2]))
    assert np.all(y["prior"][1::2]==y["prior"][1])
    assert np.isfinite(y["log"]).all() and np.max(y["log"][:,:,11])<1.e-8
    return dict(cpu=original["sha"],gpu=j["sha"],positions=delta.tolist(),
                changed_times=mismatches.tolist(),counts=j["counts"],outer=j["outside"],same_start=True)


if __name__=="__main__":
    q=inspect(Path(sys.argv[1]))
    print(json.dumps(q))
