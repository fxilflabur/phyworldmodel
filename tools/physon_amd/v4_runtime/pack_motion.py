"""Back up all three missing-data training arms. None enters the standard release."""
from build4 import W,S,Path,sha,read,write_json,zipfile
import hashlib
import json

STAGE=W.parent/"physon-v04-motion-20261226"
DATA=S.parents[1]/"projects/world-model/amd_v04_motion_20261226"
LOCK="bbd0fab33054c1b74761f65f7324c6cbd799d3843bff13712030e7efd90755e7"


def pack():
    folder=STAGE/"records"
    lock=folder/"lock.json"
    assert sha(lock)==LOCK
    weights=read(lock)["weights"]
    assert len(weights)==24
    scores=read(folder/"tables/summary.json")
    assert scores["lock"]==LOCK and len(scores["primary"])==2
    panel=read(folder/"panel.json")
    assert panel["lock"]==LOCK
    for name,h in panel["files"].items():
        assert sha(STAGE/"inputs"/name)==h
    files={}
    for seed in range(101,109):
        receipt=read(folder/f"score/scoreMotion_{seed}.json")["result"]
        p=DATA/f"stats/motion_{seed}.npz"
        assert sha(p)==receipt["stats_sha"]
        files[p.name]=receipt["stats_sha"]
    dest=S/"FT6-motion-checkpoints.zip"
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED) as z:
        z.write(lock,"motion/lock.json")
        for name,h in weights.items():
            assert Path(name).name==name and name.endswith(".pt")
            f=DATA/"models"/name
            assert sha(f)==h
            z.write(f,"motion/"+name)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for name,h in weights.items():
            assert hashlib.sha256(z.read("motion/"+name)).hexdigest()==h
    summary=dict(name=dest.name,size=dest.stat().st_size,sha=sha(dest),lock=LOCK,program=sha(Path(__file__)),
                 weights=weights,panel=sha(folder/"panel.json"),inputs=len(panel["files"]),scores=files)
    write_json(W/"records/motion.json",summary)
    print(dest.name,dest.stat().st_size,summary["sha"])


if __name__=="__main__":
    pack()
