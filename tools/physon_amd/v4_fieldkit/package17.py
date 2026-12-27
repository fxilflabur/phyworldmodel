"""Portable research release containing non-test optical inputs, no hidden demonstration labels."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile
import torch
import numpy as np
from gate32 import R,W,S,digest,read
from origin17 import pictures,Mesh3,Rig,KIT
from families import make15,make16
from matter16 import Interior
from probe16 import pictures16,PULSE
from volume13 import DATES

DVR,SDV=[Path(os.environ[k]) for k in ("DVR","SDV")]
SEAL="e3c39c575fa8527e48e970d8a21b93937c6a523b6f60d9b4a12fb7474d6b462f"
HOME=S/"physon-field"
MODULES=("local15","inverse16","matter16","probe16","support17")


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


def illustrations(root):
    m=Mesh3()
    rig=Rig(m)
    geom=Interior(m)
    d=make15(m,"demo",0,8)
    x=d["truth"]
    # Fixed choice, no selection on predictions or scores.
    idx=1
    cut=lambda data,i:{k:v[i:i+1] for k,v in data.items()}
    frames=pictures(rig,x,15,"demo",0)
    npz(root/"moving.npz",cut(d["prior"],idx))
    packets(root/"tracking",frames,idx)
    npz(W/"motion_ref.npz",dict(**cut(x,idx),kick=d["kick"][idx:idx+1]))
    d=make16(m,"demo",0,1)
    responses,res=pictures16(geom,rig,d,"demo",0)
    assert all(torch.equal(v[:1],v[1:]) for v in d["prior"].values())
    frames=pictures(rig,d["truth"],16,"demo",0)
    npz(root/"public.npz",cut(d["prior"],0))
    for j,key in enumerate(("A","B")):
        packets(root/("survey"+key),responses,j,True)
        packets(root/("impact"+key),frames,j)
        npz(W/f"core{key}_ref.npz",dict(**cut(d["truth"],j),field=d["material"][j:j+1],missing=d["gap"][j:j+1]))
    refs={f:digest(W/f) for f in ("motion_ref.npz","coreA_ref.npz","coreB_ref.npz")}
    return dict(references=refs,source="demo",moving=idx,twins=0,probe_residual=float(res.max()),
                twin_contrast=float((d["material"][0]-d["material"][1]).abs().mean()))


def main():
    torch.set_num_threads(3)
    prior=Path(os.environ["PUB"])/"physon-ft11-14-complete.zip"
    assert digest(prior)==KIT and digest(DVR/"records/lock.json")==SEAL
    lock=read(DVR/"records/lock.json")
    assert digest(DVR/"records/strategy.json")==lock["strategy"]
    prior_values=read(DVR/"records/strategy.json")["prior"]
    HOME.mkdir()
    with zipfile.ZipFile(prior) as z:
        assert z.testzip() is None
        for name in z.namelist():
            src=Path(name).relative_to("physon-fusion")
            target=(HOME/"base"/src).resolve()
            assert target.is_relative_to(HOME/"base")
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as f:
                f.write(z.read(name))
    for folder in ("weights","model","sample"):
        (HOME/folder).mkdir()
    for name,h in lock["weights"].items():
        assert digest(SDV/"models"/name)==h
        shutil.copyfile(SDV/"models"/name,HOME/"weights"/name)
    for name in MODULES:
        source=DVR/f"src/{name}.py"
        assert digest(source)==lock["programs"][f"src/{name}.py"]
        shutil.copyfile(source,HOME/f"model/{name}.py")
    for name in ("field17.py","START.txt"):
        shutil.copyfile(W/"src"/name,HOME/name)
    sample=illustrations(HOME/"sample")
    files={str(f.relative_to(HOME)):digest(f) for f in sorted(HOME.rglob("*")) if f.is_file()}
    assert sum(k.endswith(".pt") for k in files)==168
    meta=dict(schema="physon-v04-field",lock=SEAL,parent=KIT,files=files,prior=prior_values,
              settings=lock["policy"],seeds=lock["seeds"],dates=DATES,probes=PULSE)
    save(HOME/"index.json",meta)
    dest=S/"physon-ft15-17-runtime.zip"
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in [*files,"index.json"]:
            z.write(HOME/name,HOME.name+"/"+name)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(files)+1
    save(R/"package.json",dict(name=dest.name,size=dest.stat().st_size,sha=digest(dest),meta=meta,
              sample=sample,manifest=digest(HOME/"index.json"),program=digest(Path(__file__))))
    print("BUILT",sample,len(files)+1,dest.stat().st_size,digest(dest),flush=True)


if __name__=="__main__":
    main()
