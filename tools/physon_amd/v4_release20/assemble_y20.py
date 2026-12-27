"""Assemble a self-contained add-on over the immutable primary release."""
from pathlib import Path
import os
import json
import torch
import numpy as np
import zipfile
import hashlib
import shutil
from gate32 import R,S,W,read,digest
from import20 import SPACE
from families20 import geometry,generate,probe_images,unseen,intervene,frames
from grid19 import probe

YWORK,YDATA=[Path(os.environ[k]) for k in ("YWORK","YDATA")]
SEAL="f35a41bfe997121970f6c1913d7214c49906eaece11c0c72e018545cb14a9428"
PARENT="93289983aad181287f8d3e9afdb659eb9c20910917c25f93406df12f5a83a038"
HOME=S/"physon-followup"
MODULES=("deadline18","refine19","safe20","matched20")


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


def demo(folder):
    # New demo namespace, fixed at index 41 and substep 89 before any readout.
    m,rig,_=geometry(0,"cpu")
    d=generate(m,"A","demo",41,1)
    p=d["prior"]
    d["acquisition"],_=probe(m,p,truth=d)
    _,kick=unseen(m,p,"demo",41)
    cut=lambda x:{k:v[:1] for k,v in x.items() if torch.is_tensor(v)}
    npz(folder/"public.npz",cut(p))
    packets(folder/"survey",probe_images(rig,d,"A","demo",41),0,True)
    refs={}
    for mode in ("still","kick"):
        w=m.world(p,None,d["field"],d["gap"])
        if mode=="kick":
            w.advance(89)
            intervene(w,89,kick[:,0])
        d[mode]=w.finish()
        k=("late" if mode=="kick" else mode)+"_reference.npz"
        npz(W/k,dict(**cut(d[mode]),event=np.array(89 if mode=="kick" else 200)))
        refs[k]=digest(W/k)
    shots=frames(rig,d,"demo",41)
    for k,v in shots.items():
        packets(folder/("late" if k=="kick" else k),v,0)
    return refs


def main():
    torch.set_num_threads(3)
    prior=S/"physon-ft18-20-complete.zip"
    assert digest(prior)==PARENT and digest(YWORK/"records/lock.json")==SEAL
    lock=read(YWORK/"records/lock.json")
    HOME.mkdir()
    for k in ("extension","weights","example","first"):
        (HOME/k).mkdir()
    with zipfile.ZipFile(prior) as z:
        assert z.testzip() is None
        for k in z.namelist():
            f=(HOME/"first"/Path(k).relative_to("physon-transfer")).resolve()
            assert f.is_relative_to(HOME/"first")
            f.parent.mkdir(exist_ok=True,parents=True)
            with f.open("xb") as stream:
                stream.write(z.read(k))
    for name in MODULES:
        src=YWORK/f"src/{name}.py"
        assert digest(src)==lock["programs"]["src/"+name+".py"]
        code=src.read_bytes()
        (HOME/f"extension/{name}.py").write_bytes(code)
    for k,h in lock["weights"].items():
        f=YDATA/"models"/k
        assert digest(f)==h
        shutil.copyfile(f,HOME/"weights"/k)
    for k in ("revision20.py","RUN.txt"):
        shutil.copyfile(W/"src"/k,HOME/k)
    refs=demo(HOME/"example")
    files={str(p.relative_to(HOME)):digest(p) for p in sorted(HOME.rglob("*")) if p.is_file()}
    assert sum(f.endswith(".pt") for f in files)==240
    assert not any(k.endswith("_truth.npz") for k in files)
    meta=dict(schema="physon-confirm20",lock=SEAL,parent=PARENT,policy=lock["policy"],seeds=lock["seeds"],files=files)
    save(HOME/"recheck.json",meta)
    name=S/"physon-ft18-20-final.zip"
    with zipfile.ZipFile(name,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in [*files,"recheck.json"]:
            z.write(HOME/p,HOME.name+"/"+p)
    with zipfile.ZipFile(name) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==len(files)+1
    save(R/"package.json",dict(name=name.name,sha=digest(name),size=name.stat().st_size,manifest=digest(HOME/"recheck.json"),
          program=digest(Path(__file__)),meta=meta,sample=dict(source="demo",index=41,references=refs)))
    print("KIT",len(files)+1,digest(name),name.stat().st_size)


if __name__=="__main__":
    main()
