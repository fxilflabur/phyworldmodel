"""Check the packaged stream API against the frozen research stack on matching observations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import hashlib
import subprocess
import os
import json
import numpy as np


def digest_array(value):
    x=np.ascontiguousarray(value)
    return hashlib.sha256(x.tobytes()).hexdigest()


def execute(arm,seed,graph):
    if arm=="demoRelease" and seed==101:
        from gate32 import W,S,R,read,digest
        env=os.environ.copy()
        env.pop("PYTHONPATH",None)
        meta=read(R/"package.json")
        assert digest(S/meta["name"])==meta["sha"]
        script=W/"src/showcase7.py"
        subprocess.run([sys.executable,"-I","-B",str(script),str(W),str(S)],env=env,cwd=W,check=True)
        return dict(status="PASS",demo=digest(R/"examples.json"),work_units=17)
    if arm!="validateRelease" or seed!=101:
        raise ValueError((arm,seed))
    from gate32 import W,R,S,digest,read
    from trial7 import development
    from trial7d import build,route
    from pilot7 import packets
    from observer7 import prior_view
    from world4 import strict
    import torch
    assert os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    strict()
    torch.set_num_threads(2)
    m,base,paths=build(seed)
    d=development()
    view=prior_view(d)
    inputs=packets(m,d,True)
    prefix={k:view[0][k].cpu().numpy() for k in ("x","first")}
    prefix.update({k:view[1][k].cpu().numpy() for k in ("A","rate","ramp")})
    stream=dict(times=np.array([q.frame for q in inputs]))
    stream.update({k:torch.stack([getattr(q,k) for q in inputs],1).cpu().numpy() for k in ("seen","xy","known","broken")})
    source=read(R/"package.json")
    assert digest(S/source["name"])==source["sha"]
    tests={}
    for mode in ("OPEN","R","HR","IR","GR","H","LAST"):
        sequence=[] if mode=="OPEN" else inputs[-1:] if mode=="LAST" else inputs
        y=route(m,base,paths[mode],view,sequence)
        captured=dict(x=y["x"],v=y["v"],first=y["first"],cause=y["cause"],risk=y["cum"],residual=y["residual"],
                      violations=y["violations"],live=y["first"]>256)
        if sequence:
            captured["count"]=y["logs"][-1][8]
            captured["posterior"]=y["logs"][-1][6]
        tests["LAST-HR" if mode=="LAST" else mode]={k:digest_array(v.cpu().numpy()) for k,v in captured.items()}
        del y,captured
    del m,base,paths,d,view,inputs
    torch.cuda.empty_cache()
    with TemporaryDirectory(dir=W/"state",prefix="isolated_") as scratch:
        root=Path(scratch)
        np.savez(root/"dev.npz",**prefix,**stream)
        (root/"expected.json").write_text(json.dumps(tests),encoding="utf8")
        env=os.environ.copy()
        env.pop("PYTHONPATH",None)
        script=W/"src/check_package7.py"
        z=subprocess.run([sys.executable,"-I","-B",str(script),str(root),str(S/source["name"])],
                         env=env,cwd=root,check=True,text=True,capture_output=False)
        receipt=read(root/"review.json")
        assert all(t["equal"] and t["finite"] for t in receipt["checks"])
        assert len(receipt["checks"])==7
    return dict(status="PASS",source=source["sha"],work_units=len(tests)*64*2,isolated=True,
                reference=digest(Path(__file__)),checker=digest(script),**receipt)
