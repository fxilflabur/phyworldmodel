"""Register independent per-bond probability and constrained choice tests."""
import sys
import datetime as dt
from baseS import ROOT,HOME,HERE,SEEDS,SPACE,jsonread,jsonwrite,sha,load_parent,SEAL

ALLOWED=set()
PLAN=[("test",panel,condition,j,64) for panel,condition in (("joint","joint"),("notch","normal")) for j in (0,1)]


def meta():
    load_parent()
    manifest=jsonread(HERE/"manifest.json")
    assert set(manifest)=={f.name for f in HERE.iterdir() if f.is_file() and f.name!="manifest.json"}
    for k,v in manifest.items():
        assert sha(HERE/k)==v
    assert {"FT26S-protocol.md","FT26S-design.md"}.issubset(manifest)
    weights={}
    for seed in SEEDS:
        f=HOME/"weights"/f"model_{seed}.pt"
        assert jsonread(f.with_suffix(".json"))["sha"]==sha(f)
        weights[f.name]=sha(f)
    jobs=("s_pilot","s_cache5","s_cache6","s_bench","s_train5","s_train6")
    for job in jobs:
        assert (ROOT/"s_records"/job/"rc").read_text().strip()=="0",job
    policy=jsonread(HOME/"selection.json")
    return dict(version="ft26s-v1",space=SPACE,plan=[list(q) for q in PLAN],seeds=list(SEEDS),weights=weights,
                source=manifest,files=sha(HERE/"manifest.json"),inputs=sha(HOME/"inputs.json"),
                calibration=sha(HOME/"selection.json"),event_rule=policy["event_rule"],
                physical_rule=policy["physical_rule"],parent=SEAL,bootstrap=50000)


def freeze():
    z=meta()
    z["created"]=dt.datetime.now(dt.timezone.utc).isoformat()
    assert not (HOME/"scores").exists()
    jsonwrite(HOME/"seal.json",z)
    print("LOCK",sha(HOME/"seal.json"))


def unlock(digest):
    f=HOME/"seal.json"
    assert sha(f)==digest
    z=jsonread(f)
    z.pop("created")
    assert z==meta()
    ALLOWED.update(PLAN)
    return z


def permit(stage,panel,condition,j,n):
    return (stage,panel,condition,j,n) in ALLOWED


if __name__=="__main__":
    assert sys.argv[1:]==["freeze"]
    freeze()
