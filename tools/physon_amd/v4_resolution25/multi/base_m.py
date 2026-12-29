"""Read-only FT24 inference. All FT25M writes are rooted in the independent run directory."""
import os,sys
from pathlib import Path
import torch
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ["FT_ROOT"]).resolve()
ROOM = WORK/"private"/"multi"
RECEIPT = Path(os.environ.get("FT_RECEIPT",ROOM))
os.environ["FT_ROOT"] = os.environ["FT24_PARENT"]
REV24 = "0c3d97929a31a2a1"
CODE24 = Path(os.environ["RUN24"])/"source"/REV24
sys.path.insert(0,str(CODE24))
from env24 import read,write,sha,ROOT as ROOT24,runtime,numpy
LOCK24 = "a4d55d952b934c441c70199a75089fb73b2ec11f8416b41b317651d880bfe317"
LOCK25 = "8aeb8ecbb294d86eac1ebaa9967a4b7db7ebb3d604e675bb3b2d1302d1c243a3"
SEEDS = (101,102,103,104)
START = dict(bench=250300000,fit=250310000,dev=250320000,test=250330000,show=6144)


def configuration():
    assert not WORK.is_relative_to(ROOT24) and RECEIPT.resolve().is_relative_to(WORK)
    assert sha(ROOT24/"private/primary.json")==LOCK24
    assert sha(WORK/"private/sealed/lock.json")==LOCK25
    return read(ROOT24/"private/primary.json")


def setup(seed):
    assert seed in SEEDS
    meta = configuration()
    app = runtime(seed,"cuda")
    from train24 import load_model
    net = load_model(seed,"set","cuda",meta)
    return app,net,meta["policy"]["set"]


def scene(context,split,mode,start,n):
    from families24 import acquire
    from world24 import Mixture
    from refine22 import SplitMesh,refine
    app,_,_ = context
    if split in ("fit","dev") and mode!="trio":
        raise ValueError("held-out materials")
    m,rig,p,frames,truth,perm,err = acquire(app,"demo",mode,START[split]+start,n)
    assert float(err.max())<2.e-5
    g = SplitMesh(m)
    z = Mixture(m,p,None,truth["prob"],truth["absent"])
    z,_ = refine(g,z)
    z.advance(80)
    if z.fault.any() or float(z.res.max())>2.e-5:
        raise RuntimeError("invalid teacher")
    return g,rig,p,frames,perm,z


def infer_state(context,g,rig,p,frames):
    from network24 import infer
    from world24 import Mixture
    from transfer25 import fork
    app,net,policy = context
    m = g.old
    est = infer(m,rig,p,frames,app.physics,net,policy,True)
    w = Mixture(m,p,app.physics,est["prob"],est["absent"])
    w.advance(64)
    short = fork(w)
    w.advance(80)
    if w.fault.any() or float(w.res.max())>2.e-5:
        raise RuntimeError("bad prediction prefix")
    return est,w,short
