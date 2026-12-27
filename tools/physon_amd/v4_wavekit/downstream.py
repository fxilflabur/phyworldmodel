"""Reference-side validation on development data. The independent runner receives public inputs only."""
import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from gate32 import W,S,R,digest,read
from package_wave import WX,SW,LOCK


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x.detach().cpu().numpy()).tobytes()).hexdigest()


def development():
    import torch
    import core32 as C
    prep=read(WX/"records/prepared.json")["files"]
    chunks=[]
    for j in range(0,64,16):
        f=SW/f"work/dev_{j:04d}.pt"
        assert digest(f)==prep[f.name]["sha"]
        chunks.append(C.pack(f))
    return {k:torch.cat([s[k] for s in chunks]).cuda() for k in chunks[0]}


def load_net(model,k):
    import torch
    cfg=read(WX/"records/lock.json")
    assert digest(WX/"records/lock.json")==LOCK
    f=SW/"models"/k
    assert digest(f)==cfg["weights"][k]
    model.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
    return model.eval().requires_grad_(False).cuda()


def two(stage):
    import torch
    from trial7d import build
    from observer7 import prior_view
    from pilot7 import packets
    from state8 import rollout
    from optical9 import simulate
    from tracker9 import VisualTracker
    from quality9 import render
    from engine7 import predict
    d=development()
    m,base,p=build(101)
    entry=p["HR"]
    view=prior_view(d)
    assert torch.equal(view[1]["axis"],torch.einsum("nj,bkj->bnk",m.ref,d["A"]))
    settings=tuple(read(WX/"records/strategy.json")["confidence"]["values"])
    inputs={k:view[0][k].cpu().numpy() for k in ("x","first")}
    inputs.update({k:view[1][k].cpu().numpy() for k in ("A","rate","ramp")})
    ref={}
    if stage==8:
        seq=packets(m,d,True)
        inputs.update({k:torch.stack([getattr(q,k) for q in seq],1).cpu().numpy() for k in ("seen","xy","known","broken")})
        items=("HR","HOLD","REVISE","ENERGY")
    else:
        seq,_=render(d,"dev",0)
        inputs.update(rgb=torch.stack([v.rgb for v in seq],1).cpu().numpy(),
                      depth=torch.stack([v.depth for v in seq],1).cpu().numpy().astype(np.uint16))
        items=("S","V","D","VD","VD8","A")
    for k in items:
        if stage==8:
            y=rollout(m,base,entry,view,seq,k,settings)
        else:
            mode="VD" if k=="VD8" else k
            tracker=None if k=="A" else load_net(VisualTracker(),f"cam{mode}_101.pt")
            y=simulate(m,base,entry,view,seq,tracker,mode,settings if k=="VD8" else None)
        vals={key:y[key] for key in ("x","v","first","cause","violations","residual")}
        vals["risk"]=y["cum"]
        if stage==8 or k=="VD8":
            vals["work"]=y["work"]
        if stage==9:
            vals["seen"]=torch.stack([p.seen for p in y["measurements"]],1)
            vals["tracked"]=torch.stack([p.xy for p in y["measurements"]],1)
        ref[k]={name:signature(x) for name,x in vals.items()}
        del vals,y
    return inputs,ref


def three():
    from bodies10 import Mesh3,model_inputs,cases
    from material10 import VolumeTransformer
    from dynamics10 import evolve
    m=Mesh3("cuda")
    net=load_net(VolumeTransformer(),"volume_101.pt")
    state=model_inputs(cases(m,"dev",0,64))
    ref={}
    for k in ("multi","homogeneous","uncut","ghost"):
        y=evolve(m,state,net,k)
        ref[k]={name:signature(y[name]) for name in ("x","v","first","hit","impulse","energy","contact","residual","violations")}
    return {k:v.cpu().numpy() for k,v in state.items()},ref


def execute(arm,seed,graph):
    import torch
    from world4 import strict
    strict()
    assert seed==101 and arm in ("check8","check9","check10")
    stage=int(arm[5:])
    cfg=read(R/"package.json")
    assert digest(S/cfg["name"])==cfg["sha"]
    with torch.no_grad():
        inputs,ref=three() if stage==10 else two(stage)
    torch.cuda.empty_cache()
    with TemporaryDirectory(dir=W/"state",prefix="stage"+str(stage)+"_") as name:
        directory=Path(name)
        np.savez(directory/"development.npz",**inputs)
        (directory/"expected.json").write_text(json.dumps(ref),encoding="utf8")
        env=os.environ.copy()
        env.pop("PYTHONPATH",None)
        checker=W/"src/isolated.py"
        subprocess.run([sys.executable,"-I","-B",str(checker),name,str(S/cfg["name"]),str(stage),
                        str(W/"demo")],env=env,check=True,cwd=directory)
        receipt=read(directory/"checked.json")
        assert all(all(row.values()) for row in receipt["fields"].values())
    return dict(status="PASS",stage=stage,models=len(ref),release=cfg["sha"],work_units=2*64*len(ref),
                source="dev",runner=digest(Path(__file__)),check=digest(checker),**receipt)
