"""Portable replay of the 41 separate demonstrations. Report device deltas without changing gates."""
import sys
import os
import numpy as np
import platform
from pathlib import Path
import argparse
import json
import hashlib


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def evaluate(folder):
    kit=folder/"physon-fusion"
    samples=kit/"samples"
    prior=kit/"prior/sample"
    info=Path(__file__).resolve().parents[3]/"results/amd_v04_close14"
    pkg=read(info/"package.json")
    previous=read(info.parent/"amd_v04_fusekit/package.json")["meta"]["files"]
    hashes=dict(previous,**pkg["index"]["files"],**{"controls.json":pkg["manifest"]})
    for name,h in hashes.items():
        assert sha(kit/name)==h
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    sys.path.insert(0,str(kit))
    from refined14 import Controlled
    from suite14 import load_npz
    import torch
    torch.set_num_threads(2)
    api=Controlled(101)
    from suite import load_camera
    outputs=read(info/"examples.json")["files"]
    report=dict(device="cpu",seed=101,threads=2,os=platform.system(),python=platform.python_version(),torch=str(torch.__version__),
                numpy=np.__version__,package=pkg["sha"],program=sha(Path(__file__)),items={})
    for filename,h in outputs.items():
        if filename.endswith("_reference.npz"):
            continue
        f=folder/"replays"/filename
        assert sha(f)==h
        stage,method=f.stem.split("_",1)
        if stage=="ft13":
            y=api.run3(load_npz(samples/"ft13.npz"),samples/"ft13",method)
        elif stage=="ft14":
            camera,mode=method.split("_",1)
            state=load_npz(samples/("ft14_known.npz" if mode=="known" else "ft14.npz"))
            y=api.run3(state,samples/camera,"multi" if mode=="joint" else mode,True)
        elif stage=="ft11":
            prefix,series=api.old.stream.read_stream(prior/"observed.npz")
            y=api.bonds(prefix,series,method)
        else:
            mode,k=method.split("_")
            color,z=load_camera(prior if k=="clear" else samples/"jpeg65",mode)
            y=api.track2(load_npz(prior/"start.npz"),color,z,mode,"old" if k in ("clear","jpeg") else k)
        ref=load_npz(f)
        step=256 if stage in ("ft11","ft12") else 160
        assert not y["violations"].any() and np.isfinite(y["x"]).all() and np.isfinite(y["v"]).all()
        dx=np.abs(y["x"]-ref["x"])
        terminal=np.linalg.norm(y["x"][:,-1]-ref["x"][:,-1],axis=-1).mean()
        v=dict(events=int(np.sum(y["first"]!=ref["first"])),
               end_changes=int(np.sum((y["first"]<=step)!=(ref["first"]<=step))),
               mean_end=float(terminal),max_position=float(dx.max()),max_velocity=float(abs(y["v"]-ref["v"]).max()),
               violations=0)
        if stage=="ft14":
            v.update(cpu=int(y["hypothesis"][0]),gpu=int(ref["hypothesis"][0]),
                     posterior_gap=float(abs(y["probabilities"]-ref["probabilities"]).max()))
        report["items"][filename]=v
        print(filename,"different events",v["events"],"end changes",v["end_changes"],"mean end",terminal,flush=True)
    assert len(report["items"])==41
    return report


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("--record",type=Path)
    a=p.parse_args()
    r=evaluate(a.archive.resolve(strict=True))
    if a.record:
        with a.record.open("x",encoding="utf8",newline="\n") as stream:
            json.dump(r,stream,indent=2,sort_keys=True,allow_nan=False)
            stream.write("\n")
