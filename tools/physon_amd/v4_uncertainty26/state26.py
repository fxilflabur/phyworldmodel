"""Restartable step-80 worlds. All subsequent forces come from one intact state."""
import numpy as np
import torch
from common import solid,numpy
from memory22 import DYNAMIC,BELIEF,PUBLIC,clone_state,validate,jump,drive,model_hash
from reconcile20 import Reconciled
from mechanics20 import Meter
from transfer20 import checksum
from writeback import inputs,predict,correct

MEMORY=("peak","history","rate","loss","cost_cap")
SCHEMA="physical-bank26-v1"


def attach(app,m,w,z,direct=False):
    if direct:
        return Meter(m,w,None,z,None,False)
    ctrl=app.primary.model("V")
    return Reconciled(m,w,ctrl,z,app.policy["volume"][1],False).configure(z)


def detach(w,ctrl):
    w.net,w.m=ctrl.inner,ctrl.base
    ctrl.w=None


def integrate(app,m,rig,p,z,images,recovery,reference_prediction=None,show=False):
    w=m.world(p,solid(app),z["material"],z["absent"])
    ctrl=attach(app,m,w,z)
    try:
        w.advance(80)
        if reference_prediction is not None:
            for key in ("x","v","live","first","neighbors"):
                assert torch.equal(getattr(w,key),getattr(reference_prediction,key)),key
        data=inputs(m,rig,p,z,w,images)
        before=torch.stack([w.frames[t][0] for t in (44,56,68,80)],1)
        old=w.first.clone()
        model,gains=recovery
        charge=correct(m,p,w,predict(model,data),gains)
        assert torch.equal(w.first,old) and torch.equal(w.live,w.first>80)
        assert len(ctrl.log)==0 and not ctrl.loss.any()
        state=clone_state(w)
        validate(m,p,z,state)
        saved=dict(z=z,state=state,ctrl={k:getattr(ctrl,k).clone() for k in MEMORY},charge=charge)
        early=torch.stack([w.frames[t][0] for t in range(0,80,4)],1) if show else None
        return saved,before,early
    finally:
        detach(w,ctrl)


def unpack(app,m,p,saved,direct):
    z,state=saved["z"],saved["state"]
    validate(m,p,z,state)
    w=m.world(p,solid(app),z["material"],z["absent"])
    ctrl=attach(app,m,w,z,direct)
    for k in DYNAMIC:
        v=state[k]
        dest=getattr(w,k)
        if dest is not None and (dest.dtype!=v.dtype or dest.shape!=v.shape):
            raise ValueError("Bad dynamic field "+k)
        setattr(w,k,v.clone())
    w.step=80
    w.frames={}
    w.mark()
    if not direct:
        assert torch.equal(ctrl.cost_cap,saved["ctrl"]["cost_cap"])
        for k in MEMORY:
            v=saved["ctrl"][k]
            if not v.isfinite().all():
                raise ValueError(k)
            setattr(ctrl,k,v.clone())
    return w,ctrl


def future(app,m,p,saved,direct=False,action="free"):
    if action not in ("free","pulse"):
        raise ValueError("Expected a registered future")
    w,ctrl=unpack(app,m,p,saved,direct)
    try:
        w.advance(96)
        ctrl.record=True
        act=w.x.new_zeros(len(w.x),3)
        if action=="pulse":
            w.advance(112)
            act=jump(w,drive(m,p)[112])
        w.advance(160)
        original=saved["state"]["first"]
        assert torch.equal(w.first[original<=80],original[original<=80])
        assert torch.equal(w.live,w.first>160)
        assert len(ctrl.steps)==64 and w.fault.sum()==0 and w.res.max()<=2.e-5
        frames=[w.frames[t] for t in range(80,161,4)]
        x,v,energy=[torch.stack(z,1) for z in zip(*frames)]
        force,discount=[torch.stack(z,1) for z in zip(*ctrl.steps)]
        budget=torch.stack(ctrl.log,1) if ctrl.log else x.new_zeros(len(x),64,2)
        assert budget.shape==(len(x),64,2)
        assert (budget[...,0]-budget[...,1]).max()<=1.e-4
        assert discount.min()>=0. and discount.max()<=1.
        # A break committed at t acted at t. No later force is legal.
        at=torch.arange(96,160,device=m.device)[None,:,None]
        assert not (force*(w.first[:,None]<=at)).any()
        output=dict(x=x,v=v,first=w.first,energy=energy,pair=force,loss=discount,budget=budget,
                    impulse=w.impulse,work=w.work,correction=w.net_kin,charge=saved["charge"],action=act,
                    residual=w.res,violations=w.fault,live=w.live)
        assert all(v.isfinite().all() for v in output.values())
        return output
    finally:
        detach(w,ctrl)


def encode(app,m,p,bank,weights):
    if len(bank)!=4 or weights.shape!=(len(p["x"]),4):
        raise ValueError("Four physical branches required")
    d=dict(version=np.array(SCHEMA),seed=np.array(app.seed),step=np.array(80),grid=np.array(m.shape),
           cut=np.array(m.cut),a=numpy(m.a),b=numpy(m.b),identity=numpy(m.keep),weights=numpy(weights),
           force_net=np.array(model_hash(solid(app))),guard_net=np.array(model_hash(app.primary.model("V"))))
    for k,v in p.items():
        d["p_"+k]=numpy(v)
    for j,s in enumerate(bank):
        validate(m,p,s["z"],s["state"])
        for name in ("z","state","ctrl"):
            for k,v in s[name].items():
                d[f"b{j}_{name}_{k}"]=numpy(v)
        d[f"b{j}_charge"]=numpy(s["charge"])
    d["digest"]=np.array(checksum(d))
    return d


def decode(app,d):
    if str(d["digest"])!=checksum(d) or str(d["version"])!=SCHEMA or int(d["seed"])!=app.seed:
        raise ValueError("Wrong schema, digest or seed")
    if int(d["step"])!=80 or str(d["force_net"])!=model_hash(solid(app)) or str(d["guard_net"])!=model_hash(app.primary.model("V")):
        raise ValueError("Wrong checkpoint time or dynamics")
    mesh,_,cut=app.primary.domain(d["grid"])
    m=cut if bool(d["cut"]) else mesh
    for key,v in (("a",m.a),("b",m.b),("identity",m.keep)):
        if not np.array_equal(d[key],numpy(v)):
            raise ValueError("Changed topology or IDs")
    def read(k):
        return torch.as_tensor(d[k],device=m.device)
    p={k:read("p_"+k) for k in PUBLIC}
    m.validate(p)
    weights=read("weights")
    if weights.shape!=(len(p["x"]),4) or weights.min()<0 or not torch.allclose(weights.sum(1),torch.ones_like(weights[:,0])):
        raise ValueError("Invalid state weights")
    bank=[]
    for j in range(4):
        s={"charge":read(f"b{j}_charge")}
        for prefix,keys in (("z",BELIEF),("state",DYNAMIC),("ctrl",MEMORY)):
            s[prefix]={k:read(f"b{j}_{prefix}_{k}") for k in keys}
        validate(m,p,s["z"],s["state"])
        bank.append(s)
    expected=12+len(PUBLIC)+4*(1+len(BELIEF)+len(DYNAMIC)+len(MEMORY))
    if len(d)!=expected:
        raise ValueError("Unexpected state fields")
    return m,p,bank,weights
