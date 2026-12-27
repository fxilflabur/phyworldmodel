"""Rebuild the Git-only statistical panel and the independent sensor/physics replay."""
import csv
import argparse
import json
import hashlib
from pathlib import Path
from base64 import b64encode
import numpy as np

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[2]
R=TOP/"results/amd_v04_fusion"
K=TOP/"results/amd_v04_fusekit"
DATES=(8,20,32,44,56,68,80,96)


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def table(name,root=R):
    with (root/"tables"/(name+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def arrays(f):
    with np.load(f,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def b64(data):
    return b64encode(data).decode("ascii")


def binary(a,scale=1):
    v=np.rint(a*scale)
    assert np.isfinite(v).all() and abs(v).max()<32768
    return b64(v.astype("<i2").tobytes())


def averages(again=False):
    root=R.parent/"amd_v04_refine" if again else R
    out={}
    labels="pos vel f1 precision recall window p95".split()
    chosen={11:"early_survivor kin_abs lost255 drag255 earlier later",12:"early_survivor kin_abs coverage pixel_error gain",
            13:"future_f1 onset j_err kin_abs stop overlap",14:"future_f1 material link material_acc link_acc joint nll"}
    hist=table("trajectory",root)
    for stage in range(11,15):
        rows={}
        for v in table(f"metrics_FT{stage}",root):
            path,g=v["path"],v["group"]
            result={k:float(v[k]) if v[k] else None for k in labels+chosen[stage].split()}
            result["curve"]=[float(x["pos"]) for x in hist if int(x["stage"])==stage and x["path"]==path
                                                        and x["group"]==("low" if g=="miss" else g)]
            assert len(result["curve"])==(33 if stage<=12 else 41)
            assert abs(result["curve"][-1]-result["pos"])<1e-8
            rows.setdefault(g,{})[path]=result
        out[str(stage)]=rows
    if again:
        return dict(summary=out,gates=table("gates",root),performance=table("performance",root))
    timeline={}
    traces=table("timeline")
    for g in ("main","low","stress"):
        timeline[g]={}
        for k in ("known","joint","biased","known_explicit","joint_explicit"):
            x=[r for r in traces if r["group"]==g and r["path"]==k]
            timeline[g][k]=[np.mean([float(z["joint"]) for z in x if int(z["step"])==t]) for t in DATES]
    return dict(summary=out,gates=table("gates"),timeline=timeline,performance=table("performance"))


def film(folder):
    from PIL import Image
    root=folder/"physon-fusion"
    sample=root/"samples"
    replay=folder/"replays"
    final=K.parent/"amd_v04_close14"
    for top,files in ((replay,read(final/"examples.json")["files"]),(root,read(K/"package.json")["meta"]["files"])):
        for name,h in files.items():
            assert hashlib.sha256((top/name).read_bytes()).hexdigest()==h
    def images(key):
        result=[]
        for t in DATES:
            row=[]
            for v in range(3):
                path=sample/key/f"cam{v}"
                with Image.open(path/f"depth_{t:03d}.png") as im:
                    depth=np.asarray(im)
                    assert depth.shape==(192,192) and depth.max()<65536
                row.append([b64((path/f"rgb_{t:03d}.png").read_bytes()),b64(depth.astype("<u2").tobytes())])
            result.append(row)
        return result
    def scale(a,ref,offset=0):
        xyz=a["x"][0].astype("float64")
        delta=xyz-ref["x"][0].astype("float64")
        err=np.sqrt((delta*delta).sum(-1)).mean(-1)
        spatial=xyz.shape[-1]==3
        values=dict(x=binary(xyz-offset,3900 if spatial else 8192),first=binary(a["first"][0]),
                    error=err.round(9).tolist())
        if spatial:
            values.update(hit=int(a["hit"][0]),impulse=float(a["impulse"][0]),
                          contact=[[0.,0.,0.],*a["contact"][0].tolist()])
        else:
            v=a["v"][0].astype("float64")
            values.update(kin=(.5*(v*v).sum(-1).mean(-1)).round(10).tolist())
        if "seen" in a:
            x=a["seen"][0]
            values["seen"]=x.sum(1).astype(int).tolist()
        if "mix" in a:
            values["mix"]=a["mix"][0].astype(float).round(6).tolist()
        if "dynamic" in a:
            values["dynamic"]=a["dynamic"][0].tolist()
        if "probabilities" in a:
            values.update(posterior=a["probabilities"][0].astype(float).round(8).tolist(),
                          chosen=int(a["hypothesis"][0]))
            branches=[]
            for j in range(4):
                p=a["branch_x"][0,j].astype("float64")
                e=np.linalg.norm(p-ref["x"][0],axis=-1).mean(-1)
                branches.append(dict(x=binary(p,3900),first=binary(a["branch_first"][0,j]),error=e.round(9).tolist()))
            values["branches"]=branches
            for i,t in enumerate(DATES):
                k=int(a["probabilities"][0,i].argmax())
                np.testing.assert_array_equal(a["online_x"][0,i],a["branch_x"][0,k,t//4])
            values["online"]=a["probabilities"][0].argmax(-1).tolist()
        return values
    mesh=arrays(root/"prior/frozen/mesh.npz")
    sheet=arrays(replay/"sheet_reference.npz")
    grid=mesh["x0"].astype("float64")-19.5
    chart={"ref":scale(sheet,sheet,grid)}
    for stage in (11,12):
        for path in sorted(replay.glob(f"ft{stage}_*.npz")):
            chart[path.stem]=scale(arrays(path),sheet,grid)
    assert len(chart)==13
    active=arrays(replay/"ft13_multi.npz")
    solid=arrays(sample/"ft13.npz")
    core=arrays(sample/"ft14.npz")
    cases={}
    for key in ("ft13","alt0","alt1","alt2","ft14"):
        ref=arrays(replay/(key+"_reference.npz"))
        item=dict(camera=images(key),ref=scale(ref,ref),paths={})
        files=sorted(replay.glob("ft13_*.npz" if key=="ft13" else f"ft14_{key}_*.npz"))
        for p in files:
            if p.name.endswith("_reference.npz"):
                continue
            arm=p.stem.removeprefix("ft13_" if key=="ft13" else "ft14_"+key+"_")
            item["paths"][arm]=scale(arrays(p),ref)
        assert len(item["paths"])==(13 if key=="ft13" else 4)
        cases[key]=item
    return dict(cases=cases,src=binary(mesh["src"]),dst=binary(mesh["dst"]),sheet=chart,
                a=active["axis_a"].tolist(),b=active["axis_b"].tolist(),mask=core["shell"][0].tolist(),
                cat=solid["category"][0].tolist(),boundary=150,dates=list(DATES))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    view=(SRC/"lab14.html").read_text(encoding="utf8")
    data=averages()
    data["recheck"]=averages(True)
    def build(path):
        raw=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)
        doc=view.replace("__DATA__",raw)
        if a.check:
            assert doc==path.read_text(encoding="utf8"),path
        else:
            path.write_text(doc,encoding="utf8",newline="\n")
        print("VERIFIED" if a.check else "CREATED",path.name,path.stat().st_size)
    build(TOP/"docs/FT11-14-review.html")
    if a.archive:
        data["lab"]=film(a.archive)
        build(a.archive/"FT11-14-lab.html")


if __name__=="__main__":
    main()
