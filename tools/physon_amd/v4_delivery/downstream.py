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


def execute(arm,seed,graph):
    import torch
    from trial7d import build
    from world4 import strict
    from pilot7 import packets
    from observer7 import prior_view
    from tracker9 import VisualTracker
    from quality9 import render
    from trial8r import optical
    from revision8 import advance
    from finalize import REV,RLOCK
    assert arm in ("fix8","fix9") and seed==101
    strict()
    m,base,paths=build(seed)
    d=development()
    view=prior_view(d)
    cfg=read(R/"package.json")
    assert digest(S/cfg["name"])==cfg["sha"] and digest(REV/"records/lock.json")==RLOCK
    settings=cfg["index"]["settings"]
    x={k:view[0][k].cpu().numpy() for k in ("x","first")}
    x.update({k:view[1][k].cpu().numpy() for k in ("A","rate","ramp")})
    references={}
    with torch.no_grad():
        if arm=="fix8":
            seq=packets(m,d,True)
            x.update({k:torch.stack([getattr(q,k) for q in seq],1).cpu().numpy() for k in ("seen","xy","known","broken")})
            cases=("LATCH","SHARP")
        else:
            frames,_=render(d,"dev",0)
            x.update(rgb=torch.stack([p.rgb for p in frames],1).cpu().numpy(),
                     depth=torch.stack([p.depth for p in frames],1).cpu().numpy().astype(np.uint16))
            net=load_net(VisualTracker(),"camVD_101.pt")
            cases=("VDR",)
        for k in cases:
            y=optical(m,base,paths["HR"],view,frames,net,settings) if k=="VDR" else advance(m,base,paths["HR"],view,seq,settings,k=="LATCH")
            values={name:signature(y[name]) for name in ("x","v","work","cause","first","residual","violations")}
            values.update(risk=signature(y["cum"]),released=signature(torch.stack([a[2] for a in y["transitions"]],1)))
            if k=="VDR":
                values["tracked"]=signature(torch.stack([a.xy for a in y["measurements"]],1))
            references[k]=values
            del y
    with TemporaryDirectory(dir=W/"state",prefix="check_") as name:
        path=Path(name)
        np.savez(path/"dev.npz",**x)
        (path/"hashes.json").write_text(json.dumps(references))
        env=os.environ.copy()
        env.pop("PYTHONPATH",None)
        child=W/"src/verify_output.py"
        subprocess.run([sys.executable,"-I","-B",str(child),name,str(S/cfg["name"]),str(W)],env=env,cwd=path,check=True)
        result=read(path/"result.json")
    assert all(all(g.values()) for g in result["checks"].values())
    return dict(status="PASS",source="dev",work_units=len(references)*128,reference=digest(Path(__file__)),
                checker=digest(child),package=cfg["sha"],**result)
