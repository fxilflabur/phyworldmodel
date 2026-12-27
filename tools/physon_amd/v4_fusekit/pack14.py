"""Build a sealed offline kit with illustration-only inputs, never a test trajectory."""
from pathlib import Path
import os
import hashlib
import shutil
import json
import zipfile
import torch
import numpy as np
from PIL import Image
import cv2
from gate32 import W,S,R,digest,read
from volume13 import Mesh3,DATES
from rig13 import Rig,take_images
from scenes13 import generate3

FUS,SFU,OLD=[Path(os.environ[k]) for k in ("FUS","SFU","A89")]
SEAL="e19295862d82ff3edf1fa86cbd97c5e421fc46c469d9ec3bd3b44122156e62ba"
ARCHIVE="4905e9e6ece97238a1bb882129b290dbf1585613dfbc3a3c25b610a0d8415fc3"
HOME=S/"physon-fusion"
MODULES=("rig13","volume13","observer13","belief14","restore12","select11","memory11")


def save(f,z):
    with f.open("x",encoding="utf8") as stream:
        json.dump(z,stream,sort_keys=True,indent=2,allow_nan=False)
        stream.write("\n")


def npz(path,record):
    with path.open("xb") as f:
        np.savez_compressed(f,**record)


def sample2(path):
    source=HOME/"prior/sample"
    output=path/"jpeg65"
    output.mkdir()
    for t in (32,36,40,44,48):
        rgb=cv2.imread(str(source/f"rgb_{t}.png"))
        worked,compressed=cv2.imencode(".jpg",rgb,[cv2.IMWRITE_JPEG_QUALITY,65])
        assert worked
        decoded=cv2.imdecode(compressed,cv2.IMREAD_COLOR)
        assert cv2.imwrite(str(output/f"rgb_{t}.png"),decoded)
        assert np.array_equal(cv2.imread(str(output/f"rgb_{t}.png")),decoded)
        shutil.copyfile(source/f"depth_{t}.png",output/f"depth_{t}.png")


def sample3(folder,stage):
    m=Mesh3()
    rig=Rig(m)
    n=16 if stage==13 else 4
    data=generate3(m,stage,"example",0,n)
    y=data["truth"]
    panel=take_images(rig,y,stage,"example",0)
    groups=1 if stage==13 else 4
    # The same family is used for all four hidden interiors. Index 0 is fixed before reading outcomes.
    counts=((y["first"]>0)&(y["first"]<=160)).sum(1).numpy()
    if stage==13:
        active=np.flatnonzero(counts>0)
        assert len(active)>0
        i=int(active[np.argsort(counts[active],kind="stable")[len(active)//2]])
    else:
        i=0
    prior={k:v[i:i+1].numpy() for k,v in data["public"].items()}
    if stage==14:
        npz(folder/"ft14_known.npz",prior)
        prior=dict(prior,v=prior["v"]+data["bias"][i:i+1].numpy())
    npz(folder/f"ft{stage}.npz",prior)
    info={}
    for which in range(groups):
        key=f"ft{stage}" if which==groups-1 else f"alt{which}"
        demo=folder/key
        row=i*groups+which
        demo.mkdir()
        for camera in range(3):
            root=demo/f"cam{camera}"
            root.mkdir()
            for j,step in enumerate(DATES):
                rgb=panel[j].rgb[row,camera].numpy()
                depth=panel[j].z[row,camera].numpy().astype(np.uint16)
                Image.fromarray(rgb).save(root/f"rgb_{step:03d}.png")
                Image.fromarray(depth).save(root/f"depth_{step:03d}.png")
        target={k:v[row:row+1].numpy() for k,v in y.items()}
        f=W/f"{key}_reference.npz"
        npz(f,target)
        info[key]=dict(frame=int(y["hit"][row]),breaks=int(counts[row]),hash=digest(f),
                       family=i,case=which,selection="nonzero_median" if stage==13 else "fixed_family_zero")
    if stage==14:
        for cam in range(3):
            for name in ("rgb_008.png","depth_008.png"):
                assert len({digest(folder/key/f"cam{cam}"/name) for key in info})==1
    return info


def build():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    base=OLD/"physon-ft8-10-final.zip"
    assert digest(base)==ARCHIVE and digest(FUS/"records/lock.json")==SEAL
    q=read(FUS/"records/lock.json")
    assert q["parents"][-1]==ARCHIVE
    HOME.mkdir()
    prior=HOME/"prior"
    with zipfile.ZipFile(base) as z:
        assert z.testzip() is None
        for name in z.namelist():
            key=Path(name).relative_to("physon-lab")
            f=(prior/key).resolve()
            assert f.is_relative_to(prior)
            f.parent.mkdir(exist_ok=True,parents=True)
            with f.open("xb") as fd:
                fd.write(z.read(name))
    for key in ("model","weights","samples"):
        (HOME/key).mkdir()
    for name,h in q["weights"].items():
        src=SFU/"models"/name
        assert digest(src)==h
        shutil.copyfile(src,HOME/"weights"/name)
    for k in MODULES:
        path=FUS/f"src/{k}.py"
        assert digest(path)==q["programs"][f"src/{k}.py"]
        shutil.copyfile(path,HOME/f"model/{k}.py")
    for k in ("suite14.py","QUICKSTART.txt"):
        shutil.copyfile(W/"src"/k,HOME/k)
    sample2(HOME/"samples")
    reference={}
    for stage in (13,14):
        reference.update(sample3(HOME/"samples",stage))
    print("SAMPLES",reference,flush=True)
    files={str(f.relative_to(HOME)):digest(f) for f in sorted(HOME.rglob("*")) if f.is_file()}
    assert sum(k.endswith(".pt") for k in files)==120
    meta=dict(lock=SEAL,previous=ARCHIVE,files=files,settings=q["settings"],seeds=q["seeds"],
              schema="physon-v04-fusion",steps=DATES)
    save(HOME/"manifest.json",meta)
    target=S/"physon-fusion-ft11-14.zip"
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for key in [*files,"manifest.json"]:
            z.write(HOME/key,HOME.name+"/"+key)
    with zipfile.ZipFile(target) as z:
        assert not z.testzip() and len(z.namelist())==len(files)+1
    save(R/"package.json",dict(program=digest(Path(__file__)),sha=digest(target),size=target.stat().st_size,
                  name=target.name,meta=meta,manifest=digest(HOME/"manifest.json"),demo=reference))
    print("BUILT",target.name,len(files)+1,target.stat().st_size,digest(target))


if __name__=="__main__":
    build()
