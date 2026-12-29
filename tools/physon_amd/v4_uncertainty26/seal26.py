"""Bind model, calibration, code and the two independent panels before sampling."""
from datetime import datetime,timezone
import sys
from setup26 import ROOT,HERE,SPACE,SEEDS,sha,jsonread,jsonwrite

LOCK=ROOT/"seal.json"
PLAN={"test":{"notch":256,"joint":64,"base":64,"blank":32,"swap":64},
      "repeat":{"held":256}}
BATCH=64
DECISION=512.
PERMIT=set()


def work():
    items=[]
    for stage,sets in PLAN.items():
        for panel,count in sets.items():
            for start in range(0,count,BATCH):
                n=min(count-start,BATCH)
                cost={"swap":100,"held":90,"joint":80,"notch":70,"base":60,"blank":50}[panel]
                items.append((cost,(stage,panel,start,n)))
    return [item for _,item in sorted(items,key=lambda x:-x[0])]


def metadata():
    source=jsonread(HERE/"manifest.json")
    assert set(source)=={p.name for p in HERE.iterdir() if p.is_file() and p.name!="manifest.json"}
    assert {"FT26-protocol.md","FT26R-protocol.md","FT26-design.md"}.issubset(source)
    for name,digest in source.items():
        assert sha(HERE/name)==digest,name
    jobs=["pilotA","collect6","collect7","benchA","fit6","fit7","refine6","refine7",
          "benchB","trainB6","trainB7","smokeA","coldA","cal6","cal7"]
    provenance={}
    for tag in jobs:
        r=ROOT/"records"/tag
        assert (r/"rc").read_text().strip()=="0"
        ver=(r/"source").read_text().strip()
        provenance[tag]=dict(source=ver,manifest=sha(ROOT/"release"/ver/"manifest.json"))
    hashes={}
    training={}
    for name,folder in (("first","models26"),("next","models26b")):
        hashes[name]={}
        z=ROOT/folder
        training[name]=sha(z/"inputs.json")
        for seed in SEEDS:
            f=z/f"inverse_{seed}.pt"
            digest=sha(f)
            assert jsonread(z/f"fit_{seed}.json")["sha"]==digest
            hashes[name][f.name]=digest
    policy=jsonread(ROOT/"calibration"/"rule.json")
    assert policy["second"] and policy["inverse"]==4.
    assert max(policy["grid"],key=lambda q:q["f1"])["inverse"]==DECISION
    parent="a06a091eee188d0a2f4868df9ef6afbedfd9df2eaa3f1d7fa32d9c9b44f73707"
    assert sha(ROOT/"parent.zip")==parent
    return dict(schema="ft26-v1",source=sha(HERE/"manifest.json"),files=source,parent=parent,
                weights=hashes,training=training,calibration=sha(ROOT/"calibration"/"rule.json"),
                jobs=provenance,prior=policy["prior"],inverse=policy["inverse"],decision=DECISION,
                plan=PLAN,batch=BATCH,space=SPACE,seeds=list(SEEDS),bootstrap=50000,
                confidence=.975,first_only=False,action_pair=["free","pulse"])


def freeze():
    assert not (ROOT/"scores").exists() and not (ROOT/"queue"/"formal").exists()
    z=metadata()
    z["created"]=datetime.now(timezone.utc).isoformat()
    jsonwrite(LOCK,z)
    print("SEALED",sha(LOCK),flush=True)


def open_seal(digest):
    assert sha(LOCK)==digest
    z=jsonread(LOCK)
    z.pop("created")
    assert metadata()==z
    PERMIT.update(work())
    return z


def authorized(stage,panel,start,n):
    return (stage,panel,start,n) in PERMIT


if __name__=="__main__":
    assert sys.argv[1:]==["freeze"]
    freeze()
