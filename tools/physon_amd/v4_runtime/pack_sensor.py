"""Back up the two limited-measurement training arms. Neither enters the standard release."""
from build4 import W,S,Path,sha,read,write_json,zipfile
import hashlib
import json

STAGE=W.parent/"physon-v04-sensor-20261226"
DATA=S.parents[1]/"projects/world-model/amd_v04_sensor_20261226"
LOCK="374d141d16e53a928160d8c7a4907d5b36ca289b73934ef350f4f8ae388b8a23"


def pack():
    folder=STAGE/"records"
    lock=folder/"lock.json"
    assert sha(lock)==LOCK
    weights=read(lock)["weights"]
    assert len(weights)==16
    scores=read(folder/"tables/summary.json")
    assert scores["lock"]==LOCK and not any(row["accepted"] for row in scores["primary"])
    panel=read(folder/"panel.json")
    assert panel["lock"]==LOCK
    for name,h in panel["files"].items():
        assert sha(STAGE/"inputs"/name)==h
    files={}
    for seed in range(101,109):
        receipt=read(folder/f"score/scoreMask_{seed}.json")["result"]
        p=DATA/f"stats/sensor_{seed}.npz"
        assert sha(p)==receipt["stats_sha"]
        files[p.name]=receipt["stats_sha"]
    dest=S/"FT5-sensor-checkpoints.zip"
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED) as z:
        z.write(lock,"sensor/lock.json")
        for name,h in weights.items():
            assert Path(name).name==name and name.endswith(".pt")
            f=DATA/"models"/name
            assert sha(f)==h
            z.write(f,"sensor/"+name)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for name,h in weights.items():
            assert hashlib.sha256(z.read("sensor/"+name)).hexdigest()==h
    summary=dict(name=dest.name,size=dest.stat().st_size,sha=sha(dest),lock=LOCK,program=sha(Path(__file__)),
                 weights=weights,panel=sha(folder/"panel.json"),inputs=len(panel["files"]),scores=files)
    write_json(W/"records/sensor.json",summary)
    print(dest.name,dest.stat().st_size,summary["sha"])


if __name__=="__main__":
    pack()
