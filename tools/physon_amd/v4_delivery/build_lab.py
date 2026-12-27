"""Rebuild the small Git comparison page and optional independent interactive replay."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
W,V,D=[ROOT/"results"/("amd_v04_"+n) for n in ("wave","revision","delivery")]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(root,file):
    with (root/"tables"/(file+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def metrics():
    rows={}
    gates=[]
    marks="drag255 lost255 post48 pos4 pos8 window precision recall p95 pos vel kin_abs early_survivor lost48 drag48 retracted correct_fraction f1 inter_f1 impulse_error overlap pred_breaks coverage local_mae median peak rate".split()
    for stage,folder,name,key in ((8,W,"8","metrics_FT8"),(8,V,"8R","metrics_FT8"),(9,W,"9","metrics_FT9"),
                                  (9,V,"9R","metrics_FT9"),(10,W,"10","metrics_FT10"),(10,W,"10F","refinement")):
        cost={r["path"]:r for r in table(folder,"performance")}
        optical={}
        if stage==9:
            optical={(r["path"],r["group"]):r for r in table(folder,"vision_corrected" if folder==W else "vision")}
        rows[name]={}
        for record in table(folder,key):
            path,group=record["path"],record["group"]
            x={**cost.get(path,{}),**record,**optical.get((path,group),{})}
            rows[name].setdefault(group,{})[path]={k:float(x[k]) if x.get(k) else None for k in marks}
        for gate in table(folder,"gates"):
            s=gate.get("stage") or ("FT8" if gate.get("col")=="kin_abs" else "FT9")
            if name!="10F" and s=="FT"+str(stage):
                gates.append(dict(panel=name,method=gate["left"],control=gate["right"],passed=gate["passed"]=="True",
                    change=float(gate.get("relative",gate.get("change"))),lo=float(gate["low"]),hi=float(gate["high"]),
                    wins=int(gate["wins"])))
    assert len(gates)==10 and len(rows)==6
    curves={}
    for row in table(W,"trajectory"):
        code=row["stage"][2:]
        name="/".join([code,row["group"],row["path"]])
        v=curves.setdefault(name,[])
        assert int(row["frame"])==len(v)+(0 if code=="10" else 33)
        v.append(float(row["pos"]))
    for key,vec in curves.items():
        code,group,path=key.split("/")
        x=rows[code][group][path]
        assert len(vec)==(41 if code=="10" else 32)
        np.testing.assert_allclose(vec[-1],x["pos"],atol=1e-11)
        np.testing.assert_allclose(np.mean(vec[1:] if code=="10" else vec[16:]),x["window"],rtol=1e-6,atol=1e-10)
        if code!="10":
            for frame,field in ((48,"post48"),(52,"pos4"),(56,"pos8")):
                np.testing.assert_allclose(vec[frame-33],x[field],atol=1e-11)
    assert len(curves)==57
    return dict(rows=rows,gates=gates,ledger=read(D/"ledger.json"),curves=curves)


def base64str(data):
    return base64.b64encode(data).decode("ascii")


def pack(x):
    a=np.rint(x)
    assert np.isfinite(a).all() and np.max(abs(a))<32768
    return base64str(a.astype("<i2").tobytes())


def arrays(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def trace(arr,target,offset,scale):
    x=arr["x"][0].astype("float64")
    diff=x-target["x"][0]
    err=np.sqrt((diff*diff).sum(-1)).mean(-1)
    first=arr["first"][0]
    assert np.array_equal(first,first.astype(int))
    r=dict(x=pack((x-offset)*scale),first=pack(first),error=err.round(9).tolist())
    assert np.isfinite(err).all() and err[0]==0.
    if x.shape[-1]==3:
        r.update(energy=arr["energy"][0].round(7).tolist(),hit=int(arr["hit"][0]),impulse=float(arr["impulse"][0]),
                 contact=[[0,0,0],*arr["contact"][0].tolist()],overlap=float(arr["overlap"][0]))
    else:
        v=arr["v"][0].astype("float64")
        r.update(energy=(.5*(v*v).sum(-1).mean(-1)).round(9).tolist())
        if "cause" in arr:
            r.update(cause=base64str(arr["cause"][0].astype("u1").tobytes()))
        if "tentative_history" in arr:
            for key,col in (("pending","tentative_history"),("released","released")):
                r[key]=[np.flatnonzero(a).tolist() for a in arr[col][0]]
        if "seen" in arr:
            r["seen"]=[np.flatnonzero(frame).tolist() for frame in arr["seen"][0]]
        if "pre_x" in arr:
            pre=arr["pre_x"][0].astype("float64")-target["x"][0,[4,8,12,16]]
            r["before"]=np.sqrt((pre*pre).sum(-1)).mean(-1).round(9).tolist()
    return r


def examples(folder):
    from PIL import Image
    sample=folder/"physon-lab/sample"
    demo=folder/"examples"
    manifest=read(folder/"physon-lab/manifest.json")
    for root,hashes in ((folder/"physon-lab",manifest["files"]),(demo,read(D/"examples.json")["files"])):
        for name,h in hashes.items():
            assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h
    seq=manifest["demo"]["frames"]
    frames=[]
    for n in seq:
        raw=(sample/f"rgb_{n}.png").read_bytes()
        with Image.open(sample/f"depth_{n}.png") as im:
            depth=np.asarray(im)
            assert depth.shape==(512,512) and 0<depth.min()<=depth.max()<65536
            frames.append([base64str(raw),base64str(depth.astype("<u2").tobytes())])
    volume=arrays(sample/"volume.npz")
    mesh=arrays(sample.parent/"frozen/mesh.npz")
    source=arrays(demo/"ft10/multi.npz")
    grid=mesh["x0"].astype("float64")-19.5
    assert np.array_equal(grid,np.stack(np.unravel_index(np.arange(1600),(40,40)),axis=-1)-19.5)
    result=dict(frames=frames,cat=volume["category"][0].tolist(),a=source["axis_a"].tolist(),b=source["axis_b"].tolist(),
                boundary=int(source["first_body"]),src=pack(mesh["src"]),dst=pack(mesh["dst"]),paths={})
    for key,ref,scale,offset in (("10","solid",4000,0.),("8","paper",8192,grid),("9","paper",8192,grid)):
        target=arrays(demo/(ref+"_ref.npz"))
        result["paths"][ref]=trace(target,target,offset,scale)
        for path in sorted((demo/("ft"+key)).glob("*.npz")):
            a=arrays(path)
            assert not a["violations"].any()
            result["paths"][path.stem]=trace(a,target,offset,scale)
    assert len(result["paths"])==20
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    views=[(ROOT/"docs/FT8-10-review.html",False)]
    if args.archive:
        views.append((args.archive/"FT8-10-lab.html",True))
    data=metrics()
    template=(SRC/"lab.html").read_text(encoding="utf8")
    for path,local in views:
        if local:
            data["demo"]=examples(args.archive)
        view=template.replace("__DATASET__",json.dumps(data,separators=(",",":"),ensure_ascii=False,allow_nan=False))
        if args.check:
            assert view==path.read_text(encoding="utf8"),path
        else:
            path.write_text(view,encoding="utf8",newline="\n")
        print("VERIFIED" if args.check else "WRITTEN",path.name,path.stat().st_size,"bytes")


if __name__=="__main__":
    main()
