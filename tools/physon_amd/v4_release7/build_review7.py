"""Standalone FT7 results. Optionally embed a separate synthetic, non-test full mesh example."""
import base64
import csv
import argparse
import json
from pathlib import Path
import numpy as np

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
DOCS=ROOT/"docs"
RESULT=ROOT/"results"


def table(stage,key):
    path=RESULT/f"amd_v04_{stage}/tables/{key}.csv"
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def basic():
    def floats(row,names):
        return {k:float(row[k]) for k in names.split()}
    curves={}
    for row in table("ft7d","curve"):
        if row["group"]=="low":
            continue
        key=row["group"]+"/"+row["tag"]
        arr=curves.setdefault(key,[0.])
        assert int(row["frame"])==32+len(arr)
        arr.append(float(row["mean"]))
    metrics={v["group"]+"/"+v["tag"]:floats(v,"pos vel f1 all_f1 precision recall window kin_abs early_survivor")
             for v in table("ft7d","metrics") if v["group"]!="low"}
    pairs={v["group"]+"/"+v["mode"]+"/"+v["ref"]:floats(v,"relative vel window kin_abs lo hi lo975 hi975 lo6 hi6 wins better")
           for v in table("ft7d","paired")}
    speed={v["tag"]:floats(v,"median peak time_ratio memory_ratio") for v in table("ft7d","performance")}
    events={v["tag"]+"/"+v["frame"]:floats(v,"pre post pre_vel post_vel k_abs c_abs base_k base_c known seen conflict cov_c cov_k")
            for v in table("ft7d","events") if v["group"]=="main" and v["tag"].endswith("_HR")}
    fixed={v["tag"]+"/"+v["frame"]:floats(v,"E k c brier coverage_k coverage_c")
           for v in table("ft7c","identification") if v["group"]=="main"}
    assert len(curves)==len(metrics)==34 and all(len(t)==33 for t in curves.values())
    assert len(pairs)==32 and len(speed)==17 and len(events)==8 and len(fixed)==32
    for k,v in curves.items():
        assert abs(v[-1]-metrics[k]["pos"])<1.e-10
    return dict(curves=curves,metrics=metrics,pairs=pairs,speed=speed,events=events,fixed=fixed)


def arrays(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def binary(array,dtype="<i2"):
    return base64.b64encode(np.ascontiguousarray(array,dtype=dtype).tobytes()).decode("ascii")


def demo(folder):
    pkg=folder/"physon-observer"
    mesh=arrays(pkg/"mesh.npz")
    reference=arrays(folder/"demo/reference.npz")
    prefix=arrays(pkg/"sample.npz")
    origin=mesh["x0"]-mesh["x0"].mean(0)
    factor=8192.
    def geometry(x):
        v=np.rint((x-origin)*factor)
        assert np.abs(v).max()<32767
        return binary(v)
    real=reference["x"][0]
    info=dict(points=binary(origin*2),src=binary(mesh["src"]),dst=binary(mesh["dst"]),
              truth=binary(reference["target"][0],"<f4"),scale=factor,paths={},
              seen=binary(prefix["seen"][0],"u1"),known=binary(prefix["known"][0],"u1"))
    info["paths"]["ref"]=dict(x=geometry(real),first=binary(reference["first"][0]),error=[0.]*33)
    receipt=json.loads((RESULT/"amd_v04_release7/examples.json").read_text(encoding="utf8"))
    for name,rec in receipt["cases"].items():
        out=arrays(folder/"demo"/(name+".npz"))
        pos=out["x"][0]
        err=np.linalg.norm(pos-real,axis=-1)
        assert abs(float(err[-1].mean())-rec["end"])<1.e-7
        values=dict(x=geometry(pos),first=binary(out["first"][0]),cause=binary(out["cause"][0],"u1"),
                    error=err.mean(1).tolist(),times=out["updates"].tolist())
        if name in ("X_HR","XB_HR"):
            values["materials"]=binary(out["materials"][0],"<f4")
            values["count"]=binary(out["observations"][0],"u1")
            values["prior"]=geometry(out["pre_x"][0])
            values["before"]=np.linalg.norm(out["pre_x"][0]-real[[4,8,12,16]],axis=-1).mean(1).tolist()
        info["paths"][name]=values
    assert len(info["paths"])==18
    return info


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path)
    p.add_argument("--check",action="store_true")
    p.add_argument("--replace",action="store_true")
    a=p.parse_args()
    out=DOCS/"FT7-review.html"
    data=basic()
    if a.archive:
        data["demo"]=demo(a.archive)
        out=a.archive/"FT7-observer-lab.html"
    payload=json.dumps(data,separators=(",",":"),allow_nan=False)
    assert "<" not in payload
    template=(SRC/"review7.html").read_text(encoding="utf8")
    assert template.count("__FT7__")==1
    page=template.replace("__FT7__",payload)
    if a.check:
        assert out.read_text(encoding="utf8")==page
    else:
        with out.open("w" if a.replace else "x",encoding="utf8",newline="\n") as f:
            f.write(page)
    print("PASS",out.name,len(payload),"data bytes")


if __name__=="__main__":
    main()
