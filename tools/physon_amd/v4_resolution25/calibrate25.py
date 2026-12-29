"""Calibration on independent base families, with codec and zero-excitation controls."""
import numpy as np
import torch
from common import ROOT, RECEIPT, SEEDS, timed, runtime, estimate, solid, read, write, save, load
from state25 import model, checkpoint, resume

GAINS = (.85,1.,1.15)


@torch.no_grad()
def tune(seeds):
    from population25 import observe, oracle, from_start
    from predict25 import setup,correction
    from model25 import apply
    from transfer25 import lift
    from score25 import actions
    from memory22 import suffix
    app = runtime(seeds[0])
    m,g,p,d,rig,images = observe(app,"cal","base",0,64)
    controls = actions(g,p)
    truth = suffix(g,from_start(g,p,oracle(d),None),controls)
    table = []
    for seed in seeds:
        with timed("calibrate",128,seed=seed):
            app = runtime(seed)
            est,w,short = setup(app,g,p,rig,images)
            net = model(seed,"cuda")
            delta = correction(net,g,p,est,w)
            values = []
            for gain in GAINS:
                z,_ = lift(g,w,apply(g,w,delta,gain))
                y = suffix(g,z,controls)
                values.append(float((y["x"][:,:,:m.bound]-truth["x"][:,:,:m.bound]).norm(dim=-1).mean()))
            table.append(values)
            print("CAL",seed,values,flush=True)
    best = GAINS[int(np.argmin(np.asarray(table).mean(0)))]
    write(RECEIPT/"policy.json",dict(gain=best,seeds=seeds,candidates=GAINS,position=table,
                                     criteria="minimum mean original-node position error",families=64))


@torch.no_grad()
def qa(app):
    from population25 import observe
    from predict25 import setup,correction,at_rest
    from model25 import apply,propose
    from transfer25 import lift,prefix
    from score25 import actions
    from memory22 import suffix
    m,g,p,d,rig,images = observe(app,"qa","base",0,4)
    est,w,_ = setup(app,g,p,rig,images)
    net = model(app.seed,"cuda")
    gain = 1.
    z,ledger = lift(g,w,apply(g,w,correction(net,g,p,est,w),gain))
    y = suffix(g,z,actions(g,p))
    data = checkpoint(app,w,p,est,net,gain)
    path = RECEIPT/"qa-state.npz"
    save(path,data)
    result = resume(app,net,load(path))
    values = {**y,**{"switch_"+k:v for k,v in ledger.items()}}
    equal = {k:np.array_equal(v.cpu().numpy(),result[k]) for k,v in values.items()}
    if not all(equal.values()):
        raise RuntimeError(("checkpoint comparison failed",equal))
    save(RECEIPT/"qa-future.npz",result)
    damaged = {k:v.copy() for k,v in data.items()}
    damaged["history_v"][0,0,0,0] += .125
    try:
        resume(app,net,damaged)
    except ValueError as err:
        if "damaged FT25" not in str(err):
            raise
    else:
        raise RuntimeError("modified sample accepted")
    static = {**p,"v":torch.zeros_like(p["v"])}
    w,_ = prefix(m,static,est,solid(app))
    guard = at_rest(w)
    raw = propose(net,g,static,est,w)
    trace = {}
    for key,delta in (("raw",raw),("guarded",correction(net,g,static,est,w))):
        z,ledger = lift(g,w,apply(g,w,delta,gain))
        y = suffix(g,z,{})
        trace[key] = dict(jump=float(ledger["jump_max"].max()),
                          peak_k=float(y["energy"].max()),
                          speed=float(y["v"].norm(dim=-1).max()),
                          drift=float((y["x"][:,:,:m.bound]-p["x"][:,None,:m.bound]).norm(dim=-1).max()))
    if not guard.all() or trace["guarded"]["drift"]>1.e-4:
        raise RuntimeError(("static control failed",trace))
    print("QA",trace,flush=True)
    write(RECEIPT/"qa.json",dict(seed=app.seed,families=4,equal=equal,rejected=True,static=trace))


if __name__=="__main__":
    import sys
    app = runtime()
    if sys.argv[1]=="tune":
        tune(SEEDS)
    elif sys.argv[1]=="qa":
        qa(app)
    else:
        raise ValueError("expected tune or qa")
