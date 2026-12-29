"""Read a sealed FT24 posterior and transfer it through the purely conservative FT25 branch."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys
import time
import torch
import numpy as np

REV24 = "0c3d97929a31a2a1"
SRC24 = Path(os.environ["RUN24"])/"source"/REV24
sys.path.insert(0,str(SRC24))
from env24 import runtime, ROOT, read, sha, write, numpy


def restore80(app,record):
    """Restore the FT24 state but stop before either future action."""
    from checkpoint24 import verified
    from world24 import Mixture, DYNAMIC
    m,p,z,s = verified(app,record)
    w = Mixture(m,p,app.physics,z["prob"],z["absent"])
    if (not torch.equal(w.first==0,s["first"]==0) or not torch.equal(s["live"],s["first"]==161)
            or not ((s["first"]<=80)|(s["first"]==161)).all()
            or s["neighbors"].shape!=(len(w.x),m.e,4,5)):
        raise ValueError("invalid prior state")
    for k in DYNAMIC:
        x = s[k]
        if not x.isfinite().all():
            raise ValueError("invalid state tensor")
        setattr(w,k,x.clone())
    w.frames = {}
    w.step = 80
    w.mark()
    return m,p,z,w


def branch(app,record):
    from transfer25 import lift, fork
    from memory22 import drive, suffix
    from refine22 import SplitMesh
    m,p,z,w = restore80(app,record)
    g = SplitMesh(m)
    q,ledger = lift(g,w)
    assert torch.equal(q.first,w.first[:,g.parent])
    assert torch.equal(q.live,w.live[:,g.parent])
    assert torch.equal(q.mat[:,:,:4],w.mat[:,g.parent,:4])
    assert torch.equal(q.mat[:,:,4],w.mat[:,g.parent,4]*torch.where(g.split,2.,1.))
    assert torch.equal(q.spring,w.spring) and torch.equal(q.damping,w.damping)
    assert torch.equal(q.mass[:,g.middle],q.mass.new_full((len(q.x),g.count_new),.125))
    controls = {t:g.interpolate(dv) for t,dv in drive(m,p).items()}
    future = suffix(g,fork(q),controls)
    free = suffix(g,fork(q),{})
    fields = dict(state_x=q.x,state_v=q.v,history=q.first,mass=q.mass,parent=g.parent,
                  coeff=q.mat,spring=q.spring,damping=q.damping,neighbors=q.neighbors)
    for action,y in (("loaded",future),("free",free)):
        fields.update({action+"_"+k:v for k,v in y.items()})
    return fields,ledger


def compare(a,b):
    assert set(a)==set(b)
    changed = {k:float((a[k]-b[k]).abs().max()) for k in a if a[k].numel() and not torch.equal(a[k],b[k])}
    return changed


@torch.no_grad()
def test(app,model,policy,mode,out):
    from families24 import acquire
    from network24 import infer
    from world24 import simulate, relabel, move_mass
    from checkpoint24 import encode,exchange
    from common import save,load
    m,rig,p,frames,hidden,perm,err = acquire(app,"demo",mode,6144,2)
    del hidden
    z = infer(m,rig,p,frames,app.physics,model,policy,True)
    trace = simulate(m,p,app.physics,z,cutpoint=True)
    record = encode(app,m,p,z,trace["state"])
    save(out/(mode+"_state.npz"),record)
    record = load(out/(mode+"_state.npz"))
    base,ledger = branch(app,record)
    save(out/(mode+"_future.npz"),base)
    k = p["materials"].shape[1]
    n = len(p["x"])
    assert not ((z["prob"]-1./k).abs()<1.e-6).all()
    failures = []
    orders = list(itertools.permutations(range(k)))
    for order in orders:
        index = torch.tensor(order,dtype=torch.long).expand(n,-1)
        alternate,check = branch(app,exchange(app,record,index))
        mismatch = compare(base,alternate)
        if mismatch:
            failures.append(dict(order=order,change=mismatch))
    # Repeat inference from the identical images under a new public encoding, one
    # permutation per twin family so the paired nominal survey remains valid.
    index = perm[::2].repeat_interleave(2,0)
    p2 = relabel(p,index)
    z2 = infer(m,rig,p2,frames,app.physics,model,policy,True)
    trace2 = simulate(m,p2,app.physics,z2,cutpoint=True)
    state2 = encode(app,m,p2,z2,trace2["state"])
    refit,_ = branch(app,state2)
    save(out/(mode+"_relabel.npz"),dict(perm=index,prob=z2["prob"],gaps=z2["gaps"],absent=z2["absent"],
         **{a:refit[a] for a in ("loaded_x","free_x","loaded_first","free_first")}))
    diff = compare(base,refit)
    broken = (base["history"]>0)&(base["history"]<=80)
    parent = (record["state_first"] if "state_first" in record else record["s_first"])
    old = (parent>0)&(parent<=80)
    row = dict(mode=mode,materials=k,families=2,examples=n,shape=list(m.shape),permutations=len(orders),
               fields=len(base),checkpoint_failures=failures,new_input_changes=diff,
               coefficient_error=float((base["coeff"]-refit["coeff"]).abs().max()),
               displacement=float((base["loaded_x"]-base["free_x"]).norm(dim=-1).mean()),
               composition_error=float((move_mass(z["prob"],index)-z2["prob"]).abs().max()),
               gap_error=float((z["gaps"]-z2["gaps"]).abs().max()),
               hard_change=int((z["absent"]!=z2["absent"]).sum()),
               nonuniform=float((z["prob"]-1./k).abs().mean()),probe_residual=float(err.max()),
               before=m.bound,after=m.bound+int(base["state_x"].shape[1]-m.n),
               dynamic_before=int(old.sum()),dynamic_after=int(broken.sum()),
               mapped_initial=int((base["history"]==0).sum()),ledger={k:float(v.abs().max()) for k,v in ledger.items()},
               residual=max(float(base[q+"_residual"].max()) for q in ("loaded","free")))
    print("BRIDGE",mode,json.dumps(row),flush=True)
    return row


@torch.no_grad()
def main(out):
    start = time.monotonic()
    out.mkdir()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1" or torch.cuda.is_available():
        raise RuntimeError("CPU bridge only")
    torch.set_num_threads(2)
    app = runtime(101,"cpu")
    from train24 import load_model
    meta = read(ROOT/"private/primary.json")
    net = load_model(101,"set","cpu",meta)
    rows = [test(app,net,meta["policy"]["set"],k,out) for k in ("trio","quad","long")]
    write(out/"bridge.json",dict(seed=101,stage="demo",start=6144,operator="B",source24=REV24,
          primary=sha(ROOT/"private/primary.json"),model=meta["weights"]["set_101.pt"],
          source=sha(__file__),records=rows,seconds=time.monotonic()-start))


if __name__=="__main__":
    main(Path(sys.argv[1]))
