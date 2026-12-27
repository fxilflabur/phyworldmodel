"""Numerical digests for non-test batches. All deployed calculations run in isolation."""
import hashlib
import json
import os
import sys
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import numpy as np
from gate32 import W,R,S,digest,read
from assemble17 import RVJ,SVJ,SEAL
from origin17 import C,build,prior2,strict,packets,prior_view,Mesh3,Rig,solid
from twins17 import network,specimen,images
from trainr17 import make,filename
from inverse16 import decode,forecast16
from matter16 import Interior
from probe16 import observe16
from support17 import run17
from trust17 import Adaptive


def head(stage):
    mode="trust" if stage==15 else "aug"
    path=SVJ/"models"/filename(stage,101,mode)
    assert digest(path)==read(RVJ/"records/lock.json")["weights"][path.name]
    net=make(stage,101,mode)
    net.load_state_dict(C.pack(path),strict=True)
    return net.eval().requires_grad_(False)


def checksum(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


def store(images,name,inputs,paired=False):
    rgb,depth=[torch.stack([getattr(x,k) for x in images],1) for k in ("rgb","z")]
    if paired:
        rgb=rgb.unflatten(0,(-1,3)).transpose(1,2)
        depth=depth.unflatten(0,(-1,3)).transpose(1,2)
    inputs[name+"rgb"]=rgb.cpu().numpy()
    inputs[name+"depth"]=depth.cpu().numpy().astype(np.uint16)


def spatial(stage,meta):
    opt=meta["policy"]
    m=Mesh3("cuda")
    geom=Interior(m)
    rig=Rig(m)
    net=solid(101)
    active=network(15,101,"node")
    gate=head(15)
    offset=32 if stage==16 else 0
    d=specimen(m,"dev",offset)
    p=d["prior"]
    measures,views=images(rig,d,"dev",offset)
    inputs={k:v.cpu().numpy() for k,v in p.items()}
    store(measures,"probe_",inputs,True)
    for kind in ("quiet","flex"):
        store(views[kind],kind+"_",inputs)
    x=observe16(geom,rig,p,net,measures)
    if stage==15:
        from shared17 import original
        prior,_=original()
        est=decode(network(16,101,"field"),x,prior,opt["16"])
    else:
        prior={k:torch.tensor(v,device=m.device) for k,v in meta["prior"].items()}
        est=decode(head(16),x,prior,opt["enhanced"])
    targets={"estimate":{k:checksum(v) for k,v in est.items()}}
    fields=("x","v","first","energy","impulse","contact","work","jumps","residual","violations")
    y=forecast16(geom,net,p,est)
    targets["off"]={k:checksum(y[k]) for k in fields}
    for kind in ("quiet","flex"):
        for mode in (("trust","always","rms") if stage==15 else ("trust",)):
            w=Adaptive(geom,rig,net,p,est,active,gate,opt["15"],mode,opt["rms"])
            for frame in views[kind]:
                w.frame(frame)
            y=w.finish()
            targets[kind+"_"+mode]={k:checksum(y[k]) for k in (*fields,"local","quality","active","prob","rms")}
    return inputs,targets


def planar(meta):
    m,base,methods=build(101)
    d=prior2("dev")
    view=prior_view(d)
    inputs={k:d[k] for k in ("A","rate","ramp")}
    inputs.update(x=view[0]["x"],first=view[0]["first"])
    measured=packets(m,d,True)
    inputs.update({k:torch.stack([getattr(p,k) for p in measured],1) for k in ("xy","known","seen","broken")})
    targets={}
    net=network(17,101,"kv")
    for c in ("X","XB"):
        seq=measured if c=="XB" else packets(m,d,False)
        for method in ("kv","recheck"):
            policy=meta["policy"]["17" if method=="recheck" else "coarse"]
            y=run17(m,base,methods["HR"],view,seq,"kv",net,policy)
            targets[c+"_"+method]={k:checksum(y[k]) for k in ("x","v","first","cause","work","cum","residual",
                                   "violations","post_force","post_loss","budget")}
            del y
    return {k:v.cpu().numpy() for k,v in inputs.items()},targets


def execute(arm,seed,graph):
    stage=int(arm[-2:])
    assert arm==f"kit{stage}" and stage in (15,16,17) and seed==101
    strict()
    pkg=read(R/"package.json")
    assert digest(S/pkg["name"])==pkg["sha"] and pkg["meta"]["lock"]==SEAL
    with torch.no_grad():
        inputs,expected=planar(pkg["meta"]) if stage==17 else spatial(stage,pkg["meta"])
    test=W/"src/isolated_r17.py"
    with TemporaryDirectory(dir=W/"state",prefix=f"f{stage}-") as folder:
        root=Path(folder)
        np.savez(root/"inputs.npz",**inputs)
        with (root/"target.json").open("x") as f:
            json.dump(expected,f)
        del inputs
        torch.cuda.empty_cache()
        env=dict(os.environ)
        env.pop("PYTHONPATH",None)
        subprocess.run([sys.executable,"-I","-B",str(test),folder,str(S/pkg["name"]),str(stage),str(W/"demo")],
                       cwd=root,env=env,check=True)
        proof=read(root/"proof.json")
    assert all(all(flags.values()) for flags in proof["fields"].values())
    return dict(stage=stage,seed=101,source="dev",isolated=True,package=pkg["sha"],
                script=digest(Path(__file__)),runner=digest(test),work_units=64*2*len(expected),**proof)
