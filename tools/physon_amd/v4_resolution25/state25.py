"""Causal state codec and a portable, single-branch FT25 continuation."""
import argparse
from pathlib import Path
import numpy as np
import torch
from common import ROOT, load, save, sha, read, runtime, numpy
from model25 import DATES, LiftTransformer

VERSION = "physon-transport25-v1"
EXTRA = {"encoding","history_x","history_v","history_clock","operator","gain","seal"}


def model(seed,device):
    folder = ROOT/"private"/"weights"
    path = folder/f"lift_{seed}.pt"
    record = read(folder/f"lift_{seed}.json")
    if record["seed"] != seed or record["sha"] != sha(path):
        raise ValueError("unexpected correction checkpoint")
    net = LiftTransformer()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return net.eval().requires_grad_(False).to(device)


def checkpoint(app,w,p,est,net,gain):
    from memory22 import clone_state,encode,model_hash
    from transfer20 import checksum
    state = encode(w.m,p,est,clone_state(w),app)
    state.update(encoding=np.array(VERSION),history_clock=np.array(DATES[:-1]),
                 operator=np.array(model_hash(net)),gain=np.array(float(gain)))
    # Only the target history is used. Final coordinates, velocity and bond history
    # are already sealed by the original FT22 state and are not duplicated.
    for i,k in enumerate(("history_x","history_v")):
        state[k] = numpy(torch.stack([w.frames[t][i][:,:w.m.bound] for t in DATES[:-1]],1))
    state["seal"] = np.array(checksum(state))
    return state


def reopen(app,net,state):
    from memory22 import decode,model_hash
    from transfer20 import checksum
    from refine22 import SplitMesh
    if state["encoding"]!=VERSION or str(state["seal"])!=checksum({k:v for k,v in state.items() if k!="seal"}):
        raise ValueError("damaged FT25 checkpoint")
    if str(state["operator"])!=model_hash(net) or not np.array_equal(state["history_clock"],DATES[:-1]):
        raise ValueError("operator or causal time mismatch")
    m,p,est,w = decode(app,{k:v for k,v in state.items() if k not in EXTRA})
    gain = float(state["gain"])
    if gain not in (.85,1.,1.15):
        raise ValueError("gain outside registered set")
    x,v = (state[k] for k in ("history_x","history_v"))
    if any(q.shape!=(len(w.x),len(DATES)-1,m.bound,3) or q.dtype!=np.float32 or
           not np.isfinite(q).all() for q in (x,v)):
        raise ValueError("invalid motion history")
    w.frames[0] = p["x"],p["v"],w.init
    for i,t in enumerate(DATES[:-1]):
        w.frames[t] = torch.as_tensor(x[:,i],device=m.device),torch.as_tensor(v[:,i],device=m.device),None
    return SplitMesh(m),p,est,w,gain


@torch.no_grad()
def resume(app, net, state, free=False):
    from predict25 import correction
    from model25 import apply
    from transfer25 import lift
    from memory22 import drive, suffix
    g,p,est,w,gain = reopen(app,net,state)
    z,ledger = lift(g,w,apply(g,w,correction(net,g,p,est,w),gain))
    controls = {} if free else {k:g.interpolate(v) for k,v in drive(g.old,p).items()}
    result = suffix(g,z,controls)
    result.update({"switch_"+k:v for k,v in ledger.items()})
    return {k:numpy(v) for k,v in result.items()}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--input",type=Path,required=True)
    args.add_argument("--output",type=Path,required=True)
    args.add_argument("--free",action="store_true")
    args.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    opts = args.parse_args()
    state = load(opts.input)
    seed = int(state["seed"])
    torch.set_num_threads(3)
    app = runtime(seed,opts.device)
    result = resume(app,model(seed,opts.device),state,opts.free)
    save(opts.output,result)
    print("FT25",result["x"].shape, "max residual",result["residual"].max())


if __name__=="__main__":
    main()
