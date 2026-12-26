"""Reconcile the six frozen phases without counting controls as new independent cases."""
from pathlib import Path
from collections import Counter
import csv
import json
import sys

ROOT=Path(__file__).resolve().parents[3]/"results"
STAGES=("p32","p32x","p32y","p33a","p33b","p33r")
D=ROOT/"amd_v03_p33r"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def main(check=False):
    totals=Counter()
    phases=[]
    leases=[]
    material_ids=set()
    starts={"p32":1190000,"p32x":1290000,"p32y":1390000,"p33a":1490000,"p33b":1590000,"p33r":1690000}
    for key in STAGES:
        f=ROOT/("amd_v03_"+key)
        usage=read(f/"account/usage.json")
        with (f/"account/leases.csv").open(encoding="utf8",newline="") as stream:
            receipts=list(csv.DictReader(stream))
        assert len(receipts)==usage["leases"] and usage["astra_calls"]==0 and usage["no_overlap"]
        assert abs(sum(float(v["seconds"]) for v in receipts)/3600-usage["gpu_hours"])<1.e-9
        for entry in receipts:
            for item in leases:
                if item["gpu"]==entry["gpu"]:
                    assert entry["end"]<=item["start"] or item["end"]<=entry["start"]
            leases.append(entry)
        result=read(f/"tables/summary.json")
        assert result["trajectories"]==usage["scored_rollouts"] and not result["violations"]
        start=starts[key]
        nominal=512 if key=="p33b" else 256
        low=0 if key=="p32x" else 64
        if key=="p32":
            panel=read(f/"panel.json")
            assert panel["first_seed"]==start and panel["last_seed"]==start+nominal+low-1
            ids=set(range(start,start+nominal+low))
        elif key=="p32x":
            panel=read(f/"panelx.json")
            assert panel["first"]==start and panel["n"]==nominal
            ids=set(range(start,start+nominal))
        else:
            lock=read(f/("frozen.json" if key=="p32y" else "seal.json"))
            assert lock["starts"]==[start,start+1000] and lock["n"]==nominal and lock["low"]==low
            ids=set(range(start,start+nominal))|set(range(start+1000,start+1000+low))
        assert not ids&material_ids
        material_ids|=ids
        row=dict(phase=key,confirmation=0 if key=="p32x" else nominal,diagnostic=nominal if key=="p32x" else 0,low=low)
        for h in ("scored_rollouts","scored_substeps","nonzero","leases","gpu_hours","astra_calls"):
            row[h]=usage[h]
        phases.append(row)
        totals.update({k:v for k,v in row.items() if k!="phase"})
    a=read(ROOT/"amd_v03_p33b/cloud-files.json")
    b=read(D/"cloud-files.json")
    total=dict(totals)
    total.update(checked_files=a["files"]+b["files"],checked_bytes=a["bytes"]+sum(b["bytes"].values()),
                 disjoint_leases=True,disjoint_material_ids=True)
    dest=D/"archive.json"
    record=dict(scope="P3.2 through P3.3R",runs=phases,totals=total)
    if check:
        assert read(dest)==record
    else:
        with dest.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(record,stream,indent=2,allow_nan=False)
            stream.write("\n")
    print("PASS",total)


if __name__=="__main__":
    main("--check" in sys.argv)
