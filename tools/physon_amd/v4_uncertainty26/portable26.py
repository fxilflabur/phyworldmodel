"""Private FT26 CPU interface. Read optical packets or restore all four physical hypotheses."""
from pathlib import Path
import argparse
import hashlib
import os
import sys
import json
import numpy as np

CODE=Path(__file__).resolve().parent
BASE=CODE.parent
sys.path.insert(0,str(CODE))
os.environ.update(RUN26=str(BASE),PARENT26=str(BASE/"physon-continuity"))
SEAL="cee57da80188b66f7daa0aed617ea1866f70e284cce50f511379108231ffb80c"


def check():
    if not __debug__:
        raise RuntimeError("Assertions required")
    files=json.loads((BASE/"inventory.json").read_text(encoding="utf8"))
    for name,h in files.items():
        f=(BASE/name).resolve()
        if not f.is_relative_to(BASE) or hashlib.sha256(f.read_bytes()).hexdigest()!=h:
            raise ValueError("Release artifact changed: "+name)
    if files.get("seal.json")!=SEAL:
        raise ValueError("Unexpected study lock")
    return len(files)


def initialize(seed):
    import torch
    from setup26 import boot
    torch.set_num_threads(3)
    return boot("cpu",(seed,))[seed]


def wrap(core,choice):
    from transfer20 import checksum
    data=dict(core,decision=np.asarray(choice,dtype=np.int64),parent=core["digest"])
    data["digest"]=np.array(checksum(data))
    return data


def unwrap(app,data):
    from transfer20 import checksum
    from state26 import decode
    if str(data["digest"])!=checksum(data):
        raise ValueError("Invalid outer snapshot")
    z=dict(data)
    choice=z.pop("decision")
    z["digest"]=z.pop("parent")
    m,p,bank,weights=decode(app,z)
    if choice.shape!=(len(weights),) or choice.dtype!=np.int64 or not ((choice>=0)&(choice<=3)).all():
        raise ValueError("Invalid physical branch ID")
    return m,p,bank,weights,choice


def fresh(app,source):
    from bank26 import modules,forecast,probabilities
    from state26 import encode
    from grid19 import ArrayRig
    from setup26 import jsonread
    from portable23 import Session
    import torch
    # The legacy packet validator uses only the application and torch in data().
    session=Session.__new__(Session)
    session.app,session.torch=app,torch
    m,rig,g,p,probe,frames=session.data("notch",source)
    q,_=g.transplant(m,p,{})
    seen=(m,rig,p,probe,g,ArrayRig(g),q,frames)
    rule=jsonread(BASE/"seal.json")
    models=modules(app,True,rule["weights"])
    result=forecast(app,seen,models,rule["inverse"],paired=False)
    score=probabilities(result["costs"],result["mass"],rule["decision"])
    return wrap(encode(app,g,q,result["bank"],result["weights"]),score.argmax(1).cpu().numpy())


def rollout(app,data,mode,action):
    import torch
    from state26 import future,attach,detach
    from common import solid
    m,p,bank,weights,choice=unwrap(app,data)
    # CPU and GPU reductions of initial confidence can differ by a few float32 ulps.
    # Verify both state digests first. Rebuild only this derived sum for the new backend.
    cap_delta=[]
    for s in bank:
        z=s["z"]
        w=m.world(p,solid(app),z["material"],z["absent"])
        trace=attach(app,m,w,z)
        try:
            computed=trace.cost_cap
            delta=computed-s["ctrl"]["cost_cap"]
            bound=4*torch.finfo(computed.dtype).eps*computed.abs().clamp_min(1.)
            if not (delta.abs()<=bound).all():
                raise ValueError("Inconsistent support budget")
            cap_delta.append(delta.clone())
            s["ctrl"]["cost_cap"]=computed.clone()
        finally:
            detach(w,trace)
    if mode=="map":
        choice=weights.argmax(1).cpu().numpy()
    if mode.startswith("H"):
        choice=np.full(len(weights),int(mode[1:]),dtype=np.int64)
    outputs=[future(app,m,p,row,False,action) for row in bank]
    result=dict(probability=weights,chosen=choice,identity=m.keep,a=m.a,b=m.b,bound=np.array(m.bound),
                action_name=np.array(action),snapshot=data["digest"],samples=np.arange(80,161,4))
    for name in ("x","v","energy","first","live","pair","loss","budget","work","impulse","action","charge"):
        values=torch.stack([y[name] for y in outputs],1)
        result[name]=values[torch.arange(len(values)),torch.as_tensor(choice)]
    result["derived_cap_delta"]=torch.stack(cap_delta,1)
    result["residual"]=torch.stack([y["residual"] for y in outputs])
    result["faults"]=torch.stack([y["violations"] for y in outputs])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=("check","save","resume"),required=True)
    p.add_argument("--seed",type=int,choices=range(101,109),default=101)
    p.add_argument("--input",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--action",choices=("free","pulse"),default="free")
    p.add_argument("--branch",choices=("H0","H1","H2","H3","map","decision"),default="decision")
    opts=p.parse_args()
    print("Verified files",check())
    if opts.task=="check":
        return
    if not opts.out or opts.out.exists():
        p.error("Specify an unused output path")
    app=initialize(opts.seed)
    import torch
    from common import load,save
    with torch.no_grad():
        if opts.task=="save":
            z=fresh(app,opts.input or BASE/"inputs.npz")
        else:
            src=load(opts.input or BASE/"snapshot.npz")
            z=rollout(app,src,opts.branch,opts.action)
        save(opts.out,z)
    print("Saved",opts.task,opts.out.name,len(z))


if __name__=="__main__":
    main()
