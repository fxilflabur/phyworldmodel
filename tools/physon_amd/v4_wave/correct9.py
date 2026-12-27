"""Rebuild the camera coverage and false-count denominators without touching the frozen export."""
import argparse
import csv
from pathlib import Path
from io import StringIO
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
TABLE=ROOT/"results/amd_v04_wave/tables"


def render():
    stream=StringIO(newline="")
    with (TABLE/"vision.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    fields=list(rows[0])+["sequences","frames"]
    w=csv.DictWriter(stream,fields,lineterminator="\n")
    w.writeheader()
    for row in rows:
        cases={"main":(0,256),"low":(256,320),"stress":(320,448)}
        a,b=cases[row["group"]]
        x=np.loadtxt(TABLE/("pixels_"+row["path"]+".csv"),delimiter=",",skiprows=1).reshape(448,8,4,-1)
        block=x[a:b]
        assert np.array_equal(block[0,:,0,1],np.arange(101,109))
        assert np.array_equal(block[0,0,:,2],[36,40,44,48])
        accepted,eligible,good,false,total,squared,before=block[...,3:].sum((0,1,2))
        assert accepted==good+false and good<=eligible
        count=block.shape[0]*block.shape[1]*block.shape[2]
        vals=dict(coverage=accepted/(count*1600),false=false/count,precision=good/accepted,recall=good/eligible,
                  local_mae=total/good,rmse=np.sqrt(squared/good),before=before/good)
        for name,value in vals.items():
            np.testing.assert_allclose(value,float(row[name])/(8 if name in ("coverage","false") else 1),rtol=1.e-9,atol=1.e-12)
        assert 0<=vals["coverage"]<=1.
        w.writerow(dict(row,**vals,sequences=(b-a)*8,frames=count))
    return stream.getvalue()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--create",action="store_true")
    args=p.parse_args()
    target=TABLE/"vision_corrected.csv"
    output=render()
    if args.create:
        with target.open("x",encoding="utf8",newline="") as f:
            f.write(output)
    else:
        assert target.read_text(encoding="utf8")==output
    print("PASS corrected coverage and false positives across 18 rows")
