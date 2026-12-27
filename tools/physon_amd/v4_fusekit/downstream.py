"""Compare the isolated deployment with research inference on non-test cases only."""
from pathlib import Path
import os
from tempfile import TemporaryDirectory
import hashlib
import subprocess
import json
import sys
import torch
import numpy as np
from gate32 import R,S,W,digest,read
from base14 import build,networks,advance,packets,prior_view,prior2,solid,strict,POLICY
from cache14 import captured,jpeg
from fit14 import HEAD,filename
from audit14 import Gain
from memory11 import propagate
from select11 import run as selective
from restore12 import rollout12
from scenes13 import generate3,Mesh3
from observer13 import predict
from rig13 import Rig,take_images,ImageSet
from volume13 import hypotheses
from belief14 import pick,evidence
FUS,SFU=Path(os.environ["FUS"]),Path(os.environ["SFU"])
SEAL="e19295862d82ff3edf1fa86cbd97c5e421fc46c469d9ec3bd3b44122156e62ba"


def signature(t):
    return hashlib.sha256(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes()).hexdigest()


def net(stage,mode="main"):
    name=filename(stage,101,mode)
    f=SFU/"models"/name
    assert digest(f)==read(FUS/"records/lock.json")["weights"][name]
    module=HEAD[stage]()
    module.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
    return module.cuda().eval().requires_grad_(False)


def two(stage,settings):
    m,base,methods=build(101)
    d=prior2("dev")
    view=prior_view(d)
    inputs={k:d[k] for k in ("x","first","A","rate","ramp")}
    inputs["x"]=inputs["x"][:,:33]
    inputs["first"]=view[0]["first"]
    assert torch.equal(torch.einsum("nj,bkj->bnk",m.ref,d["A"]),d["axis"])
    entry=methods["HR"]
    seq=packets(m,d,True)
    if stage==11:
        inputs.update({k:torch.stack([getattr(p,k) for p in seq],1) for k in ("xy","known","seen","broken")})
        network=net(11)
        cases=("dense","selective","current","rule")
    else:
        frames,_=captured(d["x"],2026131266)
        clip=jpeg(frames,65)[0]
        inputs.update(rgb=torch.stack([p.rgb for p in clip],1),depth=torch.stack([p.depth for p in clip],1))
        cases=("V_gate","VD_gate","VD_net","VD_gauss")
    targets={}
    for key in cases:
        if stage==11:
            args=(m,base,entry,view,seq,network)
            if key=="selective":
                y=selective(*args,settings["selective"])
            else:
                y=propagate(*args,settings["memory"],rule=key=="rule",static=key=="current")
        else:
            mode,method=key.split("_")
            y=rollout12(m,base,entry,view,clip,net(12,mode),mode,method,settings[mode])
            y.update(tracked=torch.stack([a.xy for a in y["measurements"]],1),
                     seen=torch.stack([a.seen for a in y["measurements"]],1))
        y["risk"]=y["cum"]
        names=("x","v","first","cause","risk","residual","violations")
        names+=("dynamic","work") if stage==11 else ("confidence","tracked","seen")
        targets[key]={k:signature(y[k]) for k in names}
        del y
    return inputs,targets


def three(stage,settings):
    m=Mesh3("cuda")
    rig=Rig(m)
    d=generate3(m,stage,"dev",0,16 if stage==14 else 64)
    frames=take_images(rig,d["truth"],stage,"dev",0)
    state=d["public"]
    base=solid(101)
    observer=Gain(net(13),settings["velocity"])
    targets={}
    if stage==14:
        # One physical scenario per independent family. No other sibling contributes measurements.
        idx=torch.arange(16,device=m.device)*4+torch.arange(16,device=m.device)%4
        frames=[ImageSet(f.step,f.rgb[idx],f.z[idx]) for f in frames]
        infer=net(14)
        options=("known","multi")
    else:
        options=("multi","single","fixed","early","log","open","rgb","memoryless")
    inputs=dict(state)
    inputs.update(rgb=torch.stack([q.rgb for q in frames],1),depth=torch.stack([q.z for q in frames],1))
    if stage==14:
        inputs["biased_v"]=state["v"]+d["bias"]
    for key in options:
        names=("x","v","first","hit","energy","contact","overlap","impulse","correction","work","jumps")
        if stage==13:
            y=predict(rig,base,observer,state,frames,key,alpha=settings["fixed"][0],beta=settings["fixed"][1])
            if key!="open":
                names+=("pre","seen","mix","delta")
        else:
            prior=state if key=="known" else dict(state,v=inputs["biased_v"])
            raw=predict(rig,base,observer,hypotheses(m,prior),frames,"open" if key=="known" else "multi",repeat=4)
            post=evidence(rig,raw,frames,False,infer,settings["learned"])
            prob=post["learned"].softmax(-1)
            chosen=prob[:,-1].argmax(-1)
            y=pick(raw,chosen,False)
            y.update(probabilities=prob,hypothesis=chosen,branch_x=raw["x"].unflatten(0,(16,4)),
                     branch_first=raw["first"].unflatten(0,(16,4)),residual=raw["residual"],violations=raw["violations"])
            names+=("branch_x","branch_first","probabilities","hypothesis")
        targets[key]={k:signature(y[k]) for k in (*names,"residual","violations")}
        del y
    return inputs,targets


def execute(arm,seed,graph):
    assert arm in ("release11","release12","release13","release14") and seed==101
    stage=int(arm[-2:])
    strict()
    pkg=read(R/"package.json")
    assert pkg["sha"]==digest(S/pkg["name"]) and pkg["meta"]["lock"]==SEAL
    with torch.no_grad():
        data,marks=(two if stage<13 else three)(stage,pkg["meta"]["settings"])
    runner=W/"src/check14.py"
    with TemporaryDirectory(dir=W/"state",prefix=f"test{stage}-") as name:
        path=Path(name)
        np.savez(path/"inputs.npz",**{k:v.cpu().numpy() for k,v in data.items()})
        (path/"expect.json").write_text(json.dumps(marks),encoding="utf8")
        del data
        torch.cuda.empty_cache()
        env=dict(os.environ)
        env.pop("PYTHONPATH",None)
        subprocess.run([sys.executable,"-I","-B",str(runner),name,str(S/pkg["name"]),str(stage),str(W/"demo")],
                       cwd=path,env=env,check=True)
        results=read(path/"output.json")
    assert all(all(row.values()) for row in results["fields"].values())
    return dict(stage=stage,source="dev",status="PASS",package=pkg["sha"],reference=digest(Path(__file__)),
               runner=digest(runner),isolated=True,seed=seed,work_units=len(marks)*results["n"]*2,**results)
