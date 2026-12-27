"""Deterministic statistical review and optional offline numerical playback."""
import argparse
from base64 import b64encode
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
D=ROOT/"results/amd_v04_field"
J=ROOT/"results/amd_v04_confirm17"
E=ROOT/"results/amd_v04_fieldkit"
Q=ROOT/"results/amd_v04_final17"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def tab(root,key):
    with (root/"tables"/(key+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def raw(f):
    with np.load(f,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def number(s):
    return None if s=="" else round(float(s),10)


def stats():
    m={}
    for name,root in (("R",J),("FT",D)):
        for stage in (15,16,17):
            def keep(k):
                return k in ("shape","pos","vel","f1","future_f1","hidden","j_err","active","mse","missing_mse",
                         "missing_f1","covered","ap","drag255","lost255","support_cost","leakage","kin_abs",
                         "healthy_force","old_impulse","new_impulse","strain","pos4","n")
            d={}
            for z in tab(root,"metrics_"+name+str(stage)):
                values={k:number(v) for k,v in z.items() if keep(k)}
                d.setdefault(z["group"],{})[z["path"]]=values
            m[name+str(stage)]=d
        m[name+"checks"]=tab(root,"gates")
    return m


def packed(z,scale):
    v=np.rint(z*scale)
    assert np.isfinite(v).all() and abs(v).max()<32768
    return b64encode(v.astype("<i2").tobytes()).decode("ascii")


def decimals(a,d=6):
    return np.asarray(a,dtype=np.float64).round(d).tolist()


def volume(y,ref):
    x=y["x"][0].astype(np.float64)
    t=ref["x"][0].astype(np.float64)
    def center(z):
        a=z[:,:150]
        return a-a.mean(1,keepdims=True)
    a,b=map(center,(x,t))
    u,_,v=np.linalg.svd(a.transpose(0,2,1)@b)
    u[:,:,-1]*=np.sign(np.linalg.det(u@v))[:,None]
    strain=np.linalg.norm(a@(u@v)-b,axis=2)
    return dict(x=packed(x,4000),material=decimals(y["mixture"][0]) if "mixture" in y else None,first=y["first"][0].astype(int).tolist(),hit=int(y["hit"][0]),
                pos=decimals(np.linalg.norm(x-t,axis=2).mean(1)),shape=decimals(strain.mean(1)),
                point=packed(np.minimum(1.,strain),25000),impulse=float(y["impulse"][0]),
                gate=round(float(y["prob"][0]),7) if "active" in y else None)


def measurement(p,e):
    return dict(real=decimals(p["field"][0]),observed=decimals(e["material"][0]),
                spread=decimals(e["sd"][0]),missing=p["missing"][0].astype(int).tolist(),
                absent=e["absent"][0].astype(int).tolist(),prob=decimals(e["prob"][0]))


def beam(z,truth):
    pred=z["post_force"][0].astype(np.float64)
    loss=z["post_loss"][0].astype(np.float64)
    t=truth["first"][0]
    tick=np.arange(192,256)[:,None]
    old=(t>128)&(t<=192)
    new=(t>192)&(t<=tick)
    lost=loss*(t>tick)
    a=pred*old
    b=pred*new
    assert not (pred*(z["first"][0]<=tick)).any()
    def top(v):
        # Display at most 100 longest/strongest individual contributions. Metrics always sum all bonds.
        return [np.argsort(-row,kind="stable")[:min(100,int((row>0).sum()))].tolist() for row in v]
    return dict(x=packed(z["x"][0,16:],1200),drag=decimals((a+b).sum(1),5),loss=decimals(lost.sum(1),5),
                old=decimals(a.sum(1),5),new=decimals(b.sum(1),5),bad=top(a+b),weak=top(lost))


def replay(home):
    sample=home/"physon-confirm"
    for root,folder in ((E,"replays"),(Q,"followup")):
        for name,h in read(root/"examples.json")["files"].items():
            assert digest(home/folder/name)==h
    mesh=sample/"base/prior/frozen/mesh.npz"
    assert digest(mesh)==read(Q/"package.json")["meta"]["files"]["base/prior/frozen/mesh.npz"]
    mesh=raw(mesh)
    first=lambda k:raw(home/"replays"/(k+".npz"))
    new=lambda k:raw(home/"followup"/(k+".npz"))
    cases={}
    item=first("ft15_local")
    ref=first("motion_ref")
    a,b=item["axis_a"],item["axis_b"]
    p=ref["x"][0,0]
    axial=np.linalg.norm(p[a]-p[b],axis=1)<1.1
    original={k:volume(first("ft15_"+k),ref) for k in ("body","rigid","smooth","visible","point","local")}
    cases["known"]=dict(ref=volume(ref,ref),runs=original,material=decimals(item["mixture"][0]))
    for k in ("quiet","flex"):
        p=new("trial_"+k+"_ref")
        off=new("trial15_off")
        candidates=dict(off=volume(off,p))
        for option in ("local","always","rms","trust"):
            candidates[option]=volume(new("trial15_"+k+"_"+option),p)
        truth=off["mixture"][0].copy()
        truth[first("ft16_A_estimate")["core"]]=p["material"][0]
        cases[k]=dict(ref=volume(p,p),runs=candidates,material=decimals(truth))
    materials={}
    for k in "AB":
        p=first("core"+k+"_ref")
        z=first("ft16_"+k+"_estimate")
        materials[k]=measurement(p,z)
        y=first("ft16_"+k+"_impact")
        truth=np.array(y["mixture"][0])
        truth[z["core"]]=p["field"][0]
        cases[k]=dict(ref=volume(p,p),runs=dict(field=volume(y,p),prior=volume(first("ft16_prior"),p),
                      raw=volume(first("ft16_"+k+"_joint"),p)),material=decimals(truth))
    assert np.array_equal(first("coreA_ref")["x"][:,0],first("coreB_ref")["x"][:,0])
    g=first("sheet_reference")
    sheet={}
    for k in ("X","XB"):
        sheet[k]={a:beam(first("ft17_"+k+"_"+a),g) for a in ("LATCH","kv","HR")}
        sheet[k]["recheck"]=beam(new("trial17_"+k),g)
    return dict(cases=cases,a=a.tolist(),b=b.tolist(),axis=axial.astype(int).tolist(),core=z["core"].tolist(),
           src=z["a"].tolist(),dst=z["b"].tolist(),materials=materials,sheet=sheet,
           left=mesh["src"].tolist(),right=mesh["dst"].tolist())


def build(home=None):
    shell=(SRC/"lab17.html").read_text(encoding="utf8")
    data=dict(stat=stats(),demo=replay(home) if home else None)
    return shell.replace("__EMBED_HERE__",json.dumps(data,separators=(",",":"),allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    for home,f in ([(None,ROOT/"docs/FT15-17-review.html")]+
                   ([(args.archive,args.archive/"FT15-17-lab.html")] if args.archive else [])):
        html=build(home).encode("utf8")
        if args.check:
            assert f.read_bytes()==html
        else:
            f.write_bytes(html)
        print(f.name,len(html),digest(f))
