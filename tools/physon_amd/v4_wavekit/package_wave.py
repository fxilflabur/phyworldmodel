"""Assemble a portable research kit. Never include official scene arrays or labels."""
import os
from pathlib import Path
import json
import zipfile
import shutil
import hashlib
import numpy as np
import torch
from PIL import Image
from gate32 import W,S,R,digest,read

WX,SW,FR,KR=[Path(os.environ[k]) for k in ("WX","SXW","F7R","K7R")]
LOCK="a09e50f99b8c5aaa0a388bdd5910501f276b65197c50fc408786ac259315b22d"
KIT=S/"physon-parallel"
BASE="3bd2c8adaa203c455ff329358be86c6ee1794de14d246110e6e8a214369e7edd"
DEMO="adfa1460281f3b7a9507b189b5ec44151dc9c945a8ed56e246644a9a1c8d62b9"
CAMSEED=2026129289


def save(path,obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


def source_example(folder):
    from bodies10 import Mesh3,cases,model_inputs
    from dynamics10 import evolve
    from raster9 import raster
    from camera9 import SEQ
    import cv2
    assert digest(KR/"physon-ft7-example.zip")==DEMO
    with zipfile.ZipFile(KR/"physon-ft7-example.zip") as z:
        from io import BytesIO
        with np.load(BytesIO(z.read("demo/reference.npz")),allow_pickle=False) as ref:
            true={k:ref[k] for k in ("x","v","first")}
    demo=folder/"sample"
    demo.mkdir()
    prefix=folder/"frozen/sample.npz"
    shutil.copyfile(prefix,demo/"observed.npz")
    with np.load(prefix,allow_pickle=False) as q:
        public={k:q[k] for k in ("x","first","A","rate","ramp")}
    np.savez_compressed(demo/"start.npz",**public)
    assert np.array_equal(public["x"][:,-1],true["x"][:,0])
    points=torch.from_numpy(true["x"][:,[t-32 for t in SEQ]])
    frames,valid=raster(points,CAMSEED)
    mov=demo/"camera.mkv"
    video=cv2.VideoWriter(str(mov),cv2.VideoWriter_fourcc(*"FFV1"),3.,(512,512))
    assert video.isOpened()
    for frame in frames:
        rgb=frame.rgb[0].numpy()
        depth=frame.depth[0].numpy().astype(np.uint16)
        Image.fromarray(rgb).save(demo/f"rgb_{frame.frame}.png")
        Image.fromarray(depth).save(demo/f"depth_{frame.frame}.png")
        video.write(rgb[:,:,::-1].copy())
    video.release()
    capture=cv2.VideoCapture(str(mov))
    for frame in frames:
        ok,pixels=capture.read()
        assert ok and np.array_equal(pixels[...,::-1],frame.rgb[0].numpy())
    assert not capture.read()[0]
    capture.release()
    # Render and select the middle nonzero fracture count among 8 demonstration-only cases.
    m=Mesh3()
    raw=cases(m,"example",0,8)
    state=model_inputs(raw)
    ref=evolve(m,state)
    counts=(ref["first"]<=160).sum(1).numpy()
    active=np.flatnonzero(counts>0)
    assert len(active)
    i=int(active[np.argsort(counts[active],kind="stable")[len(active)//2]])
    np.savez_compressed(demo/"volume.npz",**{k:t[i:i+1].numpy() for k,t in state.items()})
    y={k:v[i:i+1].numpy() for k,v in ref.items() if k in ("x","v","first","hit","contact","impulse","overlap","energy")}
    # Separate, non-test reference. Never copied into the predictor folder.
    np.savez_compressed(W/"paper_ref.npz",**true)
    np.savez_compressed(W/"solid_ref.npz",**y)
    return dict(camera=CAMSEED,rgb_equal=True,frames=list(SEQ),parent=4507301,
                volume_index=i,generated_counts=counts.tolist(),selection="median nonzero of eight, demonstration only",
                reference={f:digest(W/(f+"_ref.npz")) for f in ("paper","solid")})


def build():
    torch.set_num_threads(2)
    assert digest(WX/"records/lock.json")==LOCK and digest(KR/"physon-observer-ft7.zip")==BASE
    lock=read(WX/"records/lock.json")
    config=read(WX/"records/strategy.json")
    assert digest(WX/"records/strategy.json")==lock["strategy"] and len(lock["weights"])==40
    root=KIT
    root.mkdir()
    (root/"weights").mkdir()
    (root/"model").mkdir()
    basezip=KR/"physon-observer-ft7.zip"
    with zipfile.ZipFile(basezip) as src:
        assert src.testzip() is None
        for file in src.namelist():
            name=Path(file).relative_to("physon-observer")
            target=root/"frozen"/name
            assert target.resolve().is_relative_to(root/"frozen")
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(src.read(file))
    for name,h in lock["weights"].items():
        f=SW/"models"/name
        assert digest(f)==h
        shutil.copyfile(f,root/"weights"/name)
    for name in ("state8.py","camera9.py","tracker9.py","bodies10.py","dynamics10.py","material10.py"):
        path=WX/"src"/name
        assert digest(path)==lock["programs"]["src/"+name]
        shutil.copyfile(path,root/"model"/name)
    for name in ("suite.py","README.txt"):
        shutil.copyfile(W/"src"/name,root/name)
    example=source_example(root)
    files={str(p.relative_to(root)):digest(p) for p in root.rglob("*") if p.is_file()}
    index=dict(schema="physon-ft8-10",parent=BASE,lock=LOCK,files=files,confidence=config["confidence"],
               seeds=lock["seeds"],demo=example)
    save(root/"manifest.json",index)
    f=S/"physon-ft8-10.zip"
    with zipfile.ZipFile(f,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in sorted([*files,"manifest.json"]):
            z.write(root/name,root.name+"/"+name)
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)+1
    record=dict(meta=index,sha=digest(f),size=f.stat().st_size,name=f.name,manifest=digest(root/"manifest.json"),
                script=digest(Path(__file__)))
    save(R/"package.json",record)
    print("PACKAGE",record["size"],record["sha"],example,flush=True)


if __name__=="__main__":
    build()
