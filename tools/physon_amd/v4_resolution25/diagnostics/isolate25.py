"""New samples for a two-factor intervention. No change to the sealed main experiment."""
import sys
import hashlib
import json
from pathlib import Path
import torch
import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = "b5535b8962484e88"
sys.path.insert(0,str(HERE.parent/MAIN))
from common import ROOT, RECEIPT, SEEDS, runtime, timed, read, write, sha, save, numpy
from study25 import check
from state25 import model

ARMS = "DEHJKLMNOP"


def project_world(g,w,early,proposal,k):
    from refine22 import refine
    from transfer25 import account,body
    x,v = proposal
    z,_ = refine(g,w)
    if k in "JK":
        z.x,z.v = x.clone(),v.clone()
        z.paid_p = w.paid_p + (z.p()-w.p())
        z.paid_l = w.paid_l + (z.l()-w.l())
        z.net_kin = w.net_kin + (z.kin()-w.kin())
        if k=="K":
            z.neighbors = early.neighbors.clone()
    elif k in "LMNOP":
        if k=="P":
            b,c = g.old.bound,g.bound
            a = body(w.mass[:,:b],w.x[:,:b],w.v[:,:b],z.mass[:,:c],x[:,:c],v[:,:c])
            d = body(w.mass[:,b:],w.x[:,b:],w.v[:,b:],z.mass[:,c:],x[:,c:],v[:,c:])
            z.x,z.v = [torch.cat(row,1) for row in zip(a,d)]
        else:
            z.x,z.v = body(w.mass,w.x,w.v,z.mass,x,v)
        z.net_kin = w.net_kin.clone()
        if k=="L":
            z.first = early.first.clone()
            z.live = early.live.clone()
            z.neighbors = early.neighbors.clone()
        elif k=="O":
            later = z.live & ~early.live
            assert not ((early.first==0)&later).any()
            z.first = z.first.masked_fill(later,80.)
            z.live = z.live & ~later
    else:
        raise ValueError(k)
    if k!="L":
        original = w.first[:,g.parent]
        damaged = original<=80
        assert torch.equal(z.first[damaged],original[damaged])
    assert torch.equal(z.live,z.first>80)
    z.mark()
    entry = account(g,w,z)
    if k in "LMNOP":
        for field in ("mass","center","linear","angular","kinetic"):
            if float(entry[field].max())>2.e-6:
                raise RuntimeError(("failed constraint",k,field))
    return z,entry


def variants(g,p,est,w,net,gain):
    from refine22 import refine
    from transfer25 import lift
    from predict25 import correction
    from model25 import apply
    learned = apply(g,w,correction(net,g,p,est,w),gain)
    yield "D",*lift(g,w,learned)
    early,_ = refine(g,g.old.world(p,w.net,est["material"],est["absent"]))
    early.advance(80)
    if early.fault.any() or float(early.res.max())>2.e-5:
        raise RuntimeError("bad fine prefix")
    y = early.x,early.v
    yield "E",early,None
    yield "H",*lift(g,w,y)
    for k in "JKLMNOP":
        yield k,*project_world(g,w,early,learned if k=="N" else y,k)


@torch.no_grad()
def measure(panel,start,gain,models):
    from population25 import observe, from_start, oracle
    from predict25 import setup
    from score25 import actions,run,score
    assert panel in ("base","long") and start in (0,64)
    key = f"stress_{panel}_{start}"
    folder = ROOT/"private"/"diagnostic"
    with timed("reference",128,key=key):
        m,g,p,d,rig,images = observe(models[0][0],"stress",panel,start,64)
        control = actions(g,p)
        ref = from_start(g,p,oracle(d),None)
        reference = run(g,ref,control)
        del d
    rows = {}
    worst = 0.
    for app,net in models:
        with timed("inverse_prefix",128,key=key,seed=app.seed):
            est,w,_ = setup(app,g,p,rig,images)
        with timed("alternatives",128,key=key,seed=app.seed,arms=len(ARMS)):
            order = []
            for k,z,entry in variants(g,p,est,w,net,gain):
                y = run(g,z,control)
                vals,r = score(g,w,entry,z,ref,y,reference)
                for field,tensor in vals.items():
                    rows.setdefault(k+"_"+field,[]).append(tensor)
                worst = max(worst,r)
                order.append(k)
                del y
            assert "".join(order)==ARMS
    with timed("export",128*len(SEEDS),key=key):
        raw = {field:numpy(torch.stack(values)) for field,values in rows.items()}
        path = folder/(key+".npz")
        save(path,raw)
        write(folder/(key+".json"),dict(scheme=key,sha=sha(path),split="stress",panel=panel,start=start,
                                       families=64,seeds=SEEDS,residual=worst,faults=0,arms=list(ARMS)))
        print("DONE",key,worst,{k:float(raw[k+"_position"].mean()) for k in ARMS},flush=True)


def main(digest,panel):
    seal = read(HERE/"diagnostic.json")
    if sha(HERE/"diagnostic.json")!=digest or seal["main"]!=MAIN:
        raise ValueError("wrong diagnostic lock")
    assert all(sha(HERE/k)==v for k,v in seal["sources"].items())
    gain = check(seal["primary_lock"])
    assert seal["panels"]=={"base":128,"long":128} and seal["arms"]==ARMS
    with timed("load"):
        models = [(runtime(s),model(s,"cuda")) for s in SEEDS]
    for start in (0,64):
        measure(panel,start,gain,models)


if __name__=="__main__":
    main(*sys.argv[1:])
