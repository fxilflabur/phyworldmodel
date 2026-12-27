"""Numerical digests for disjoint non-test batches. All deployed calculations run in isolation."""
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
from package17 import DVR,SDV,SEAL
from origin17 import C,build,packets,prior2,prior_view,strict,Mesh3,Rig,solid,motion,pictures
from train17 import filename,make
from families import make15,make16
from local15 import run15
from matter16 import Interior
from probe16 import observe16,pictures16
from inverse16 import forecast16,decode
from support17 import run17
from calibrate14 import network


def checksum(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


def head(stage,mode):
    path=SDV/"models"/filename(stage,101,mode)
    assert digest(path)==read(DVR/"records/lock.json")["weights"][path.name]
    obj=make(stage,101,mode)
    obj.load_state_dict(C.pack(path),strict=True)
    return obj.eval().requires_grad_(False)


def store(images,name,inputs,paired=False):
    rgb,depth=[torch.stack([getattr(x,k) for x in images],1) for k in ("rgb","z")]
    if paired:
        rgb=rgb.unflatten(0,(-1,3)).transpose(1,2)
        depth=depth.unflatten(0,(-1,3)).transpose(1,2)
    inputs[name+"rgb"]=rgb.cpu().numpy()
    inputs[name+"depth"]=depth.cpu().numpy().astype(np.uint16)


def spatial(stage,meta):
    settings=meta["settings"]
    m=Mesh3("cuda")
    rig=Rig(m)
    net=solid(101)
    body=motion(101)
    local=head(15,"node")
    sample=make15(m,"dev",0,64) if stage==15 else make16(m,"dev",0,32)
    p=sample["prior"]
    images=pictures(rig,sample["truth"],stage,"dev",0)
    inputs={k:v.cpu().numpy() for k,v in p.items()}
    store(images,"",inputs)
    targets={}
    core=("x","v","first","contact","hit","impulse","energy","correction","work","jumps","residual","violations")
    if stage==15:
        for mode in ("body","local","rigid","blocks","smooth","log","memoryless","visible"):
            out=run15(rig,net,body,local,p,images,mode,settings["15"].get(mode,settings["15"]["local"]))
            targets[mode]={k:checksum(out[k]) for k in (*core,"local","quality")}
    else:
        geometry=Interior(m)
        responses,_=pictures16(geometry,rig,sample,"dev",0)
        store(responses,"probe_",inputs,True)
        data=observe16(geometry,rig,p,net,responses)
        prior={k:torch.tensor(v,device=m.device) for k,v in meta["prior"].items()}
        estimate=decode(head(16,"field"),data,prior,settings["16"])
        targets["estimate"]={k:checksum(v) for k,v in estimate.items()}
        for mode in ("impact","joint"):
            frames=images if mode=="joint" else None
            y=forecast16(geometry,net,p,estimate,frames,rig,body,local,settings["15"]["local"])
            targets[mode]={k:checksum(y[k]) for k in (core if frames is None else (*core,"local","quality"))}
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
    for label in ("X_kv","XB_kv","XB_LATCH","XB_self","XB_bias","XB_blind","XB_force","XB_dense"):
        c,k=label.split("_")
        seq=measured if c=="XB" else packets(m,d,False)
        net=(network(11,101) if k in ("dense","force") else None if k=="LATCH" else head(17,k))
        y=run17(m,base,methods["HR"],view,seq,k,net,meta["settings"]["17"])
        targets[label]={n:checksum(y[n]) for n in ("x","v","first","cause","work","cum","residual","violations",
                      "post_force","post_loss","budget") if n in y}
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
    test=W/"src/isolated17.py"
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
