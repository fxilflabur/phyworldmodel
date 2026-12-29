"""CPU extension for a fixed-command probability forecast and conservative physical choice."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path[:0]=[str(HERE),str(BASE/"code")]
import portable26

LOCK="04bb299e51f388133f94a5c576e5fecfb027267dc8da4897e4d20dfdce34a342"


def check():
    count=portable26.check()
    inventory=json.loads((HERE/"extension.json").read_text(encoding="utf8"))
    for name,digest in inventory.items():
        path=(HERE/name).resolve()
        if not path.is_relative_to(HERE) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError("Invalid extension artifact "+name)
    if inventory["seal.json"]!=LOCK:
        raise ValueError("Invalid experiment lock")
    return count,len(inventory)


def save_state(app,source):
    import torch
    from setup26 import jsonread
    from state26 import encode
    from bank26 import modules,forecast
    from portable23 import Session
    from grid19 import ArrayRig
    from transfer20 import checksum
    reader=Session.__new__(Session)
    reader.app,reader.torch=app,torch
    m,rig,g,p,probes,frames=reader.data("notch",source)
    q,_=g.transplant(m,p,{})
    observed=(m,rig,p,probes,g,ArrayRig(g),q,frames)
    spec=jsonread(BASE/"seal.json")
    nets=modules(app,True,spec["weights"])
    pred=forecast(app,observed,nets,spec["inverse"],paired=False)
    core=encode(app,g,q,pred["bank"],pred["weights"])
    z=dict(core,parent=core["digest"],optical_costs=pred["costs"].cpu().numpy(),
           coverage=pred["mass"].cpu().numpy(),extension=np.array(LOCK))
    z["digest"]=np.array(checksum(z))
    return z


def forecast_state(app,snapshot):
    import torch
    from state26 import decode,future
    from transfer20 import checksum
    from featuresS import public_features
    from riskS import Calibrator,KEYS
    from ruleS import probabilities,route
    from setup26 import jsonread,sha
    d=dict(snapshot)
    if str(d["digest"])!=checksum(d) or str(d.pop("extension"))!=LOCK:
        raise ValueError("Invalid FT26S snapshot")
    costs=torch.as_tensor(d.pop("optical_costs"))
    mass=torch.as_tensor(d.pop("coverage"))
    d["digest"]=d.pop("parent")
    m,p,bank,weights=decode(app,d)
    spec=jsonread(HERE/"seal.json")
    path=HERE/f"model_{app.seed}.pt"
    assert sha(path)==spec["weights"][path.name]
    net=Calibrator()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    net.eval().requires_grad_(False)
    branches=[future(app,m,p,s) for s in bank]
    model=dict(costs=costs,mass=mass,bank=bank,weights=weights)
    x,idx,sharp=public_features(app,m,p,model,branches)
    probs,risk=net(*(x[k].half().float() for k in KEYS))
    choice=route(risk.numpy().astype(np.float64),spec["physical_rule"])
    votes=x["votes"].numpy().astype(np.float64)
    _,conditional,occurrence=probabilities(votes,probs.sigmoid().numpy().astype(np.float64),spec["event_rule"])
    region=m.b<m.bound
    cuts=torch.stack([q["first"][:,region] for q in branches],-1)
    base=((cuts>96)&(cuts<=160)).double()@torch.tensor(spec["event_rule"]["fixed"],dtype=torch.float64)
    apply=lambda update:base.scatter(1,idx,torch.as_tensor(update))
    out=dict(chosen=choice,optical_weights=weights,ft26r=sharp.argmax(1),risk=risk,sensitive=idx,
             conditional=apply(conditional),event_probability=apply(occurrence),target_edges=torch.where(region)[0],
             a=m.a,b=m.b,identity=m.keep,bound=np.array(m.bound),samples=np.arange(80,161,4),
             snapshot=snapshot["digest"],residual=torch.stack([q["residual"] for q in branches]),
             faults=torch.stack([q["violations"] for q in branches]))
    for key in ("x","v","energy","first","live","pair","loss","budget","work","impulse","charge"):
        data=torch.stack([row[key] for row in branches],1)
        out[key]=data[torch.arange(len(data)),torch.as_tensor(choice)]
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task",required=True,choices=("check","save","forecast"))
    parser.add_argument("--input",type=Path)
    parser.add_argument("--seed",type=int,choices=range(101,109),default=101)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    print("Base and extension verified",check(),flush=True)
    if args.task=="check":
        return
    if not args.out or args.out.exists():
        parser.error("Choose an unused output file")
    app=portable26.initialize(args.seed)
    import torch
    from common import save,load
    with torch.no_grad():
        if args.task=="save":
            result=save_state(app,args.input or BASE/"inputs.npz")
        else:
            if args.input is None:
                parser.error("Supply the FT26S snapshot from --task save")
            result=forecast_state(app,load(args.input))
        save(args.out,result)
    print("Saved",args.out.name,len(result))


if __name__=="__main__":
    main()
