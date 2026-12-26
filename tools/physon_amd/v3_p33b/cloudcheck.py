"""End-of-run cloud inventory. Only fixed upstream paths and already recorded files."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import os
from gate32 import digest,read,W,S,R


def env(k):
    return Path(os.environ[k])


def inspect():
    roots={"p32":(env("P32"),env("S32")),"p32x":(env("PX"),env("SX")),
           "p32y":(env("PY_STAGE"),env("SY")),"p33a":(env("PZ"),env("SZ")),"p33b":(W,S)}
    jobs={"p32":("score","diag"),"p32x":("interventions",),"p32y":("confirm-run",),
          "p33a":("score",),"p33b":("score",)}
    keys={"p32":("freeze","panel"),"p32x":("xplan","panelx"),"p32y":("frozen","confirm"),
          "p33a":("seal","spatial"),"p33b":("seal","holdout")}
    audit={}
    for code,(working,storage) in roots.items():
        assert working.name=="physon-amd-v03-"+code+"-20261226"
        assert storage.name=="amd_v03_"+code+"_20261226"
        records=working/"records"
        lock,inputs=[records/(k+".json") for k in keys[code]]
        seal=read(lock)
        dataset=read(inputs)
        inventory={}
        lengths={}
        def check_file(folder,key,h):
            assert Path(key).name==key and len(h)==64
            path=storage/folder/key
            assert path.is_file() and digest(path)==h,path
            short=folder+"/"+key
            assert short not in inventory
            inventory[short]=h
            lengths[folder]=lengths.get(folder,0)+path.stat().st_size
        for name,h in seal["programs"].items():
            assert digest(working/name)==h
        for name,h in seal.get("weights",{}).items():
            check_file("models",name,h)
        for name,h in seal.get("train_data",{}).items():
            check_file("work" if name.startswith("cache_") else "data",name,h)
        for name,h in dataset["files"].items():
            check_file("oracle" if name.startswith(("material_","target_")) else "data",name,h)
        for phase in jobs[code]:
            q=read(records/phase/"queue.json")
            assert not any(q["codes"].values())
            for item in q["jobs"]:
                receipt=read(records/phase/(item["name"]+".json"))["result"]
                name=item["name"].replace("investigate","diagnose")
                check_file("stats",name+".npz",receipt["stats_sha"])
        encoded=json.dumps(inventory,sort_keys=True,separators=(",",":")).encode()
        audit[code]=dict(programs=len(seal["programs"]),files=len(inventory),bytes=lengths,
                         inventory_hash=hashlib.sha256(encoded).hexdigest(),lock=digest(lock),panel=digest(inputs))
        print(code,audit[code],flush=True)
    out=dict(at=datetime.now(timezone.utc).isoformat(),stages=audit,files=sum(v["files"] for v in audit.values()),
             bytes=sum(sum(v["bytes"].values()) for v in audit.values()),program=digest(Path(__file__)))
    with (R/"cloud-files.json").open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    print("PASS",out["files"],out["bytes"],flush=True)


if __name__=="__main__":
    assert __debug__
    inspect()
