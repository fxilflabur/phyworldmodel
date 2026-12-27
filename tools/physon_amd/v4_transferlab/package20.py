"""Build the held-out demonstration and private CPU/CUDA API, without any reference labels."""
from pathlib import Path
import os
import json
import torch
import numpy as np
import zipfile
import hashlib
import shutil
from gate32 import R,S,W,read,digest
from families20 import geometry,family,probe_images,frames
from actions19 import ACTIONS

XFER,XDATA=[Path(os.environ[k]) for k in ("XFER","XDATA")]
SEAL="61cd96812e07ff77bb7abdf729083ee6d5e35325c57161eef88970f5611c84f5"
PARENT="315a9d9198abc382e0667c4d1440a92e36a0405950de2209335c7792a5af8e1d"
HOME=S/"physon-transfer"
MODULES=("grid19","actions19","interior19","monitor18","mechanics20","consistency20","reconcile20","policy20","shield20")


def save(f,x):
    with f.open("x",encoding="utf8") as fp:
        json.dump(x,fp,sort_keys=True,allow_nan=False,indent=2)
        fp.write("\n")


def npz(f,source):
    with f.open("xb") as fp:
        np.savez_compressed(fp,**{k:(v.cpu().numpy() if torch.is_tensor(v) else v) for k,v in source.items()})


def packets(path,series,index,probe=False):
    path.mkdir()
    cut=slice(index,index+1)
    for frame in series:
        rgb,z=frame.rgb,frame.z
        if probe:
            rgb=rgb.unflatten(0,(-1,3))
            z=z.unflatten(0,(-1,3))
        npz(path/f"camera_{frame.step:03d}.npz",dict(rgb=rgb[cut],depth=z[cut].numpy().astype(np.uint16)))


def demos(root):
    refs={}
    def reference(k,p):
        f=W/(k+".npz")
        npz(f,p)
        refs[f.name]=digest(f)
    cut=lambda z:{k:v[:1] for k,v in z.items()}
    for case,part,code,group in (("motion","A",0,"demo"),("normal","B",0,"demo"),("long","B",4,"vdemo")):
        dest=root/case
        dest.mkdir()
        m,rig,groove=geometry(code,"cpu")
        d=family(m,part,group,0,n=1,forward=part=="B",cut=groove)
        npz(dest/"public.npz",cut(d["prior"]))
        packets(dest/"survey",probe_images(rig,d,part,group,0),0,True)
        if part=="A":
            obs=frames(rig,d,group,0)
            for k in ("still","kick"):
                packets(dest/k,obs[k],0)
                reference(case+"_"+k+"_truth",dict(**cut(d[k]),shock=d["shock"][:1] if k=="kick" else d["shock"][:1]*0+200))
        else:
            for k in ACTIONS:
                ref=dict(**cut(d[k]),field=d["field"][:1],gap=d["gap"][:1])
                reference(case+"_"+k+"_truth",ref)
    return refs


def main():
    torch.set_num_threads(3)
    prior=Path(os.environ["ARCH"])/"physon-ft15-17-complete.zip"
    assert digest(prior)==PARENT and digest(XFER/"records/lock.json")==SEAL
    lock=read(XFER/"records/lock.json")
    HOME.mkdir()
    for k in ("models","weights","sample20","earlier"):
        (HOME/k).mkdir()
    with zipfile.ZipFile(prior) as z:
        assert z.testzip() is None
        for k in z.namelist():
            f=(HOME/"earlier"/Path(k).relative_to("physon-confirm")).resolve()
            assert f.is_relative_to(HOME/"earlier")
            f.parent.mkdir(exist_ok=True,parents=True)
            with f.open("xb") as stream:
                stream.write(z.read(k))
    for name in MODULES:
        src=XFER/f"src/{name}.py"
        assert digest(src)==lock["programs"]["src/"+name+".py"]
        code=src.read_bytes()
        if name=="shield20":
            code=code.split(b"def risk_loss(")[0].rstrip()+b"\n"
        (HOME/f"models/{name}.py").write_bytes(code)
    for k,h in lock["weights"].items():
        f=XDATA/"models"/k
        assert digest(f)==h
        shutil.copyfile(f,HOME/"weights"/k)
    for k in ("transfer20.py","START.txt"):
        shutil.copyfile(W/"src"/k,HOME/k)
    refs=demos(HOME/"sample20")
    files={str(p.relative_to(HOME)):digest(p) for p in sorted(HOME.rglob("*")) if p.is_file()}
    assert sum(f.endswith(".pt") for f in files)==224
    assert not any(k.endswith("_truth.npz") for k in files)
    meta=dict(schema="physon-transfer20",lock=SEAL,parent=PARENT,policy=lock["policy"],seeds=lock["seeds"],files=files)
    save(HOME/"release.json",meta)
    name=S/"physon-ft18-20-complete.zip"
    with zipfile.ZipFile(name,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in [*files,"release.json"]:
            z.write(HOME/p,HOME.name+"/"+p)
    with zipfile.ZipFile(name) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==len(files)+1
    save(R/"package.json",dict(name=name.name,sha=digest(name),size=name.stat().st_size,manifest=digest(HOME/"release.json"),
          program=digest(Path(__file__)),meta=meta,sample=dict(source="demo",index=0,references=refs)))
    print("KIT",len(files)+1,digest(name),name.stat().st_size)


if __name__=="__main__":
    main()
