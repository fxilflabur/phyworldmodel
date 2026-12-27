"""Isolated numerical API checks on non-test batches. Only measured inputs go to the child."""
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
from package20 import XFER,XDATA,SEAL
from parents20 import network,previous,components,solid,strict,prior_view,baseline_model,packets,C
from grid19 import observe
from families20 import family,geometry,frames,probe_images
from fork17 import unique
from routes20 import online
from learn20 import make,filename
from interior19 import estimate
from actions19 import ACTIONS,mount
from mechanics20 import run_volume
from reconcile20 import reconcile
from consistency20 import supplemental
from sheets20 import sheet
from policy20 import run_sheet


def head(k):
    f=XDATA/"models"/filename(k,101)
    assert digest(f)==read(XFER/"records/lock.json")["weights"][f.name]
    model=make(k,101)
    model.load_state_dict(C.pack(f),strict=True)
    return model.eval().requires_grad_(False)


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
    j={"A":0,"B":2,"V":3}[part]
    m,rig,cut=geometry(j)
    family_key="A" if part=="A" else "B"
    d=family(m,family_key,"dev",j)
    p=d["prior"]
    survey=probe_images(rig,d,family_key,"dev",j)
    inputs={k:v.cpu().numpy() for k,v in p.items()}
    inputs["shape"]=np.array(m.shape)
    store(survey,"probe_",inputs,True)
    reference={}
    fields=("x","v","first","contact","work","energy","impulse","residual","violations")
    if part=="A":
        a,old=components(101)
        a.update(gate=head("A"),local=network(15,101,"node"))
        _,est=unique(a,p,survey,old)
        reference["infer"]={k:checksum(v) for k,v in est.items()}
        for label,series in frames(rig,d,"dev",j).items():
            store(series,label+"_",inputs)
            y=online(a,p,est,series,opt)
            reference[label]={k:checksum(y[k]) for k in (*fields,"jumps","local","monitor","quality")}
    else:
        net=solid(101)
        signal=observe(m,rig,p,net,survey,True)
        z=estimate(m,head("B"),signal,p,opt["prior"],opt["decode"])
        z["uncertain"]=supplemental(m,p,net,signal,z,head("E"))
        reference["infer"]={k:checksum(v) for k,v in z.items()}
        forecast=head("V")
        opts=opt["volume"][1]
        for action in ACTIONS:
            g,initial,est=mount(m,cut,p,z,action)
            if part=="V":
                y=reconcile(g,initial,est,net,action,forecast,opts)
            else:
                y=run_volume(g,initial,est,net,action)
            reference[action]={k:checksum(y[k]) for k in (*fields,"jumps","pair","loss","budget") if k in y}
            del y
    return inputs,reference


def plane(opt):
    m,net,entry,models=baseline_model("P",101)
    models["calibrated"]=head("P")
    d=sheet("dev",0)
    view=prior_view(d)
    fields={k:d[k] for k in ("A","rate","ramp")}
    fields.update(x=view[0]["x"],first=view[0]["first"])
    items=packets(m,d,True)
    fields.update({k:torch.stack([getattr(p,k) for p in items],1) for k in ("xy","known","seen","broken")})
    reference={}
    for key in ("X","XB"):
        seq=packets(m,d,key=="XB")
        y=run_sheet(m,net,entry,view,seq,models,opt["plane"])
        reference[key]={k:checksum(y[k]) for k in ("x","v","first","cause","cum","post_force","post_loss",
                         "allowance","work","residual","violations")}
        del y
    return {k:v.cpu().numpy() for k,v in fields.items()},reference


def execute(arm,seed,graph):
    assert seed==101 and arm in ("kitA","kitB","kitV","kitP")
    part=arm[-1]
    strict()
    pkg=read(R/"package.json")
    assert pkg["meta"]["lock"]==SEAL and digest(S/pkg["name"])==pkg["sha"]
    policy=pkg["meta"]["policy"]
    with torch.no_grad():
        inputs,expected=plane(policy) if part=="P" else dimension(part,policy)
    path=W/"src/isolated20.py"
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
