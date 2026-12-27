"""Assemble a standalone inference release and measurements for one held-out demonstration."""
from pathlib import Path
import json
import os
import torch
import shutil
import numpy as np
import zipfile
from gate32 import R,S,W,digest,read
from twins17 import specimen,images,Mesh3,Rig

HOME=S/"physon-confirm"
RVJ,SVJ=[Path(os.environ[k]) for k in ("RVJ","SVJ")]
SEAL="9135b80b9fb79a205abd8f061a069ba79c5dafff52e93ce8a22aebc2c2fa48f4"
KIT="b13b391628421069b3db5dce5f4df62b7513f5d4f0251efce9ed3ea7913451f8"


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
    d=specimen(m,"demo",0,1)
    probe,shots=images(Rig(m),d,"demo",0)
    first=lambda z:{k:v[:1] for k,v in z.items()}
    npz(root/"public.npz",first(d["prior"]))
    packets(root/"survey",probe,0,True)
    refs={}
    for k in ("quiet","flex"):
        packets(root/k,shots[k],0)
        f=W/f"trial_{k}_ref.npz"
        npz(f,dict(**first(d[k]),material=d["field"][:1],missing=d["gap"][:1]))
        refs[f.name]=digest(f)
    return dict(source="demo",index=0,references=refs,probe_residual=float(d["probe_residual"].max()))


def main():
    torch.set_num_threads(3)
    prior=S/"physon-ft15-17-runtime.zip"
    assert digest(prior)==KIT and digest(RVJ/"records/lock.json")==SEAL
    lock=read(RVJ/"records/lock.json")
    assert digest(RVJ/"records/strategy.json")==lock["strategy"]
    data=read(RVJ/"records/strategy.json")
    HOME.mkdir()
    with zipfile.ZipFile(prior) as z:
        assert z.testzip() is None
        for key in z.namelist():
            file=(HOME/Path(key).relative_to("physon-field")).resolve()
            assert file.is_relative_to(HOME)
            file.parent.mkdir(parents=True,exist_ok=True)
            with file.open("xb") as f:
                f.write(z.read(key))
    for name,h in lock["weights"].items():
        f=SVJ/"models"/name
        assert digest(f)==h
        shutil.copyfile(f,HOME/"weights"/name)
    assert digest(RVJ/"src/trust17.py")==lock["programs"]["src/trust17.py"]
    shutil.copyfile(RVJ/"src/trust17.py",HOME/"model/trust17.py")
    for k in ("confirm17.py","READ-ME.txt"):
        shutil.copyfile(W/"src"/k,HOME/k)
    (HOME/"trial").mkdir()
    sample=illustrations(HOME/"trial")
    files={str(f.relative_to(HOME)):digest(f) for f in sorted(HOME.rglob("*")) if f.is_file()}
    assert sum(k.endswith(".pt") for k in files)==184
    meta=dict(schema="physon-confirm-17",lock=SEAL,parent=KIT,files=files,prior=data["prior"],
              policy=lock["policy"],seeds=lock["seeds"])
    save(HOME/"replication.json",meta)
    dest=S/"physon-ft15-17-complete.zip"
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in [*files,"replication.json"]:
            z.write(HOME/name,HOME.name+"/"+name)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(files)+1
    save(R/"package.json",dict(name=dest.name,size=dest.stat().st_size,sha=digest(dest),meta=meta,
              sample=sample,manifest=digest(HOME/"replication.json"),program=digest(Path(__file__))))
    print("BUILT",sample,len(files)+1,dest.stat().st_size,digest(dest),flush=True)


if __name__=="__main__":
    main()
