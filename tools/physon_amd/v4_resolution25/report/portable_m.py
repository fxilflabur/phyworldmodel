"""Resume FT25M on CPU from an FT24 posterior plus its separate motion-history file."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import os
import argparse
import torch

ROOT = Path(__file__).resolve().parent
os.environ.update(FT_ROOT=str(ROOT),FT_PARENT=str(ROOT/"physon-followup"),RUN24=str(ROOT))
from common import runtime,solid,load,save,sha,read
from lift_m import TransferM
from state_m import restore,lift_state
from check_release import check


def models(seed):
    parent = runtime(seed,"cpu")
    weights = ROOT/"private/multi"
    info = read(weights/"lock.json")
    if seed not in info["seeds"]:
        raise ValueError("expected an FT25M seed")
    broad = weights/f"broad_{seed}.pt"
    physics = deepcopy(solid(parent))
    physics.material.load_state_dict(torch.load(broad,map_location="cpu",weights_only=True),strict=True)
    physics.eval().requires_grad_(False)
    app = SimpleNamespace(seed=seed,physics=physics,app=parent)
    path = weights/f"M_{seed}.pt"
    if sha(path)!=info["weights"][str(seed)]["M"]:
        raise ValueError("the operator and research lock differ")
    net = TransferM(True)
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return app,net.eval().requires_grad_(False)


@torch.no_grad()
def forecast(app,net,record,history,free=False,baseline=False):
    from transfer25 import lift
    from memory22 import suffix,drive
    g,p,est,w = restore(app,net,record,history)
    z,ledger = lift(g,w) if baseline else lift_state(net,g,p,est,w)
    x0,v0 = z.x,z.v
    controls = {} if free else {t:g.interpolate(v) for t,v in drive(g.old,p).items()}
    output = suffix(g,z,controls)
    output.update({"switch_"+k:v for k,v in ledger.items()})
    output.update(state_x=x0,state_v=v0,mass=z.mass,a=g.a,b=g.b,parent=g.parent,rest=g.rest,
                  core=g.old.core,ids=g.original,old=g.old.bound,after=g.bound)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("--history",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--free",action="store_true")
    p.add_argument("--baseline",action="store_true")
    args = p.parse_args()
    check()
    torch.set_num_threads(2)
    record,history = load(args.state),load(args.history)
    app,net = models(int(record["seed"]))
    output = forecast(app,net,record,history,args.free,args.baseline)
    save(args.output,output)
    print("FT25M" if not args.baseline else "FT25 B",output["x"].shape,
          "max residual",float(output["residual"].max()))


if __name__=="__main__":
    main()
