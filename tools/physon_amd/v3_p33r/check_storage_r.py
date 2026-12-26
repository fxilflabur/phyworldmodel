"""Final read-only inventory of newly trained weights, independent inputs and scored arrays."""
import hashlib
import json
from datetime import datetime,timezone
from gate32 import R,S,W,read,digest
from panelr import check,FRESH


def main():
    lock=check()
    panel=read(R/"replica.json")
    items={}
    sizes={}
    def include(name,h):
        f=S/name
        assert f.is_file() and name not in items and digest(f)==h,name
        items[name]=h
        group=name.split("/")[0]
        sizes[group]=sizes.get(group,0)+f.stat().st_size
    for name,h in lock["weights"].items():
        include("models/"+name,h)
    for name,h in panel["files"].items():
        include("data/"+name,h)
    for seed in FRESH:
        assert read(R/f"score/repeat_{seed}.json")["result"]["n"]==320
        include(f"stats/repeat_{seed}.npz",read(R/f"score/repeat_{seed}.json")["result"]["stats_sha"])
    assert len(items)==100
    tag=hashlib.sha256(json.dumps(items,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    receipt=dict(files=len(items),bytes=sizes,inventory_hash=tag,seal=digest(R/"seal.json"),
                 panel=digest(R/"replica.json"),at=datetime.now(timezone.utc).isoformat(),
                 program=digest(W/"src/check_storage_r.py"))
    with (R/"cloud-files.json").open("x",encoding="utf8") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
        f.write("\n")
    print("CONFIRMED",receipt)


if __name__=="__main__":
    main()
