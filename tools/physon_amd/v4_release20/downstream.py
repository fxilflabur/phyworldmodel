"""Compute independent hashes of secondary models on public development measurements."""
import json
import os
import sys
import hashlib
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from gate32 import W,S,R,read,digest
from assemble_y20 import YWORK,YDATA,SEAL
from import20 import C,strict,models,sheets20
from train_y20 import make,filename
from routes_y20 import watch,variants
from fork17 import unique,stop,resume
from actions19 import action,mount,ACTIONS
from families20 import frames,probe_images,geometry,family
from parents20 import prior_view,packets
from safe20 import fork
from matched20 import adjusted


def head(part):
    f=YDATA/"models"/filename(part,101)
    assert digest(f)==read(YWORK/"records/lock.json")["weights"][f.name]
    obj=make(part,101)
    obj.load_state_dict(C.pack(f),strict=True)
    return obj.eval().requires_grad_(False)


def checksum(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


def store(images,name,inputs,paired=False):
    rgb,depth=[torch.stack([getattr(x,k) for x in images],1) for k in ("rgb","z")]
    if paired:
        rgb=rgb.unflatten(0,(-1,3)).transpose(1,2)
        depth=depth.unflatten(0,(-1,3)).transpose(1,2)
    inputs[name+"rgb"]=rgb.cpu().numpy()
    inputs[name+"depth"]=depth.cpu().numpy().astype(np.uint16)


def dimension(part,opt):
    j=0 if part=="A" else 3
    m,rig,cut=geometry(j)
    d=family(m,part,"dev",j)
    p=d["prior"]
    survey=probe_images(rig,d,part,"dev",j)
    inputs={k:v.cpu().numpy() for k,v in p.items()}
    inputs["shape"]=np.array(m.shape)
    store(survey,"probe_",inputs,True)
    reference={}
    fields=("x","v","first","contact","impulse","energy","correction","work","jumps","violations","residual")
    a=models(part,101)
    a["refine"]=head(part)
    if part=="A":
        _,z=unique(a,p,survey,a["pre"])
        reference["infer"]={k:checksum(v) for k,v in z.items()}
        for label,values in frames(rig,d,"dev",j).items():
            store(values,label+"_",inputs)
            y=watch(a,p,z,values,opt)
            reference[label]={k:checksum(y[k]) for k in (*fields,"local","monitor","terminal")}
    else:
        z=variants(a,(m,rig,cut),p,survey,opt)["joint"]
        reference["infer"]={k:checksum(v) for k,v in z.items()}
        for name in ACTIONS:
            g,state,est=mount(m,cut,p,z,name)
            y=action(g,state,est,a["net"],name)
            reference[name]={k:checksum(y[k]) for k in fields}
    return inputs,reference


def plane(opt):
    model=models("P",101)
    m=model[0]
    d=sheets20.sheet("dev",0)
    view=prior_view(d)
    observed={k:d[k] for k in ("A","rate","ramp")}
    observed.update(x=view[0]["x"],first=view[0]["first"])
    items=packets(m,d,True)
    observed.update({k:torch.stack([getattr(p,k) for p in items],1) for k in ("xy","known","seen","broken")})
    reference={}
    for mode in ("X","XB"):
        seq=packets(m,d,mode=="XB")
        prefix=stop(model,view,seq)
        latch=resume(model,prefix,"LATCH",opt["old"])
        for label in ("paired","project"):
            y=adjusted(prefix,model[-1],opt["paired"],latch) if label=="paired" else fork(prefix,model[-1],opt["dynamic"])
            reference[mode+"_"+label]={k:checksum(y[k]) for k in ("x","v","first","cause","cum","post_force",
                          "post_loss","work","allowance","residual","violations")}
            del y
    return {k:v.cpu().numpy() for k,v in observed.items()},reference


def execute(arm,seed,graph):
    assert seed==101 and arm in ("releaseA","releaseB","releaseP")
    part=arm[-1]
    strict()
    pkg=read(R/"package.json")
    assert pkg["meta"]["lock"]==SEAL and digest(S/pkg["name"])==pkg["sha"]
    policy=pkg["meta"]["policy"]
    with torch.no_grad():
        inputs,expected=plane(policy) if part=="P" else dimension(part,policy)
    path=W/"src/isolated_y20.py"
    with TemporaryDirectory(dir=W/"state",prefix=f"pack{part}-") as folder:
        root=Path(folder)
        np.savez(root/"inputs.npz",**inputs)
        with (root/"target.json").open("x") as f:
            json.dump(expected,f)
        del inputs
        torch.cuda.empty_cache()
        env=dict(os.environ)
        env.pop("PYTHONPATH",None)
        subprocess.run([sys.executable,"-I","-B",str(path),folder,str(S/pkg["name"]),part,str(W/"demo")],
                       cwd=root,env=env,check=True)
        proof=read(root/"proof.json")
    assert all(all(flags.values()) for flags in proof["fields"].values())
    return dict(part=part,seed=seed,source="dev",isolated=True,package=pkg["sha"],script=digest(Path(__file__)),
                runner=digest(path),work_units=64*2*len(expected),**proof)
