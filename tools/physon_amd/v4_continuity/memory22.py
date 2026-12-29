"""FT22 state transport. No archived trajectory or oracle is needed to take the next step."""
import hashlib, numpy as np
import torch
from common import numpy, save, load, solid
from matter16 import lab
from transfer20 import checksum

T=80
END=160
PUBLIC=("x","v","mass","materials","shell")
BELIEF=("material","sd","absent","prob","uncertain")
DYNAMIC=("x","v","live","first","neighbors","hit","impulse","gap","lastforce",
         "p0","l0","paid_p","paid_l","net_kin","scale","span","init","work","res","fault")
SCHEMA="physon-state22-v1"


def drive(m,p):
    """Two known external velocity jumps on public material coordinates, no ground-truth state."""
    x=m.ref[:m.bound]
    edge=(x[:,0].abs()==x[:,0].abs().max()).float()*x[:,0].sign()
    twist=torch.stack((edge*0.,-edge*x[:,2],edge*x[:,1]),1)
    pull=torch.stack((edge,edge*x[:,2]*.15,edge*0.),1)
    size=p["v"][:,m.bound].norm(dim=1)/2.1
    def delta(s):
        v=torch.zeros_like(p["v"])
        v[:,:m.bound]=lab(s[None]*size[:,None,None],m.axes(p))
        return v
    return {80:delta(twist*.28),112:delta(.47*pull-.26*twist)}


def jump(w,dv,dx=None):
    """Charge prescribed impulses and measurement corrections to separate jump terms."""
    if dv.shape!=w.v.shape or (dx is not None and dx.shape!=w.x.shape):
        raise ValueError("Invalid external jump shape")
    p,l,k=w.p(),w.l(),w.kin()
    if dx is not None:
        w.x=w.x+dx
    w.v=w.v+dv
    dp,dl,de=w.p()-p,w.l()-l,w.kin()-k
    w.paid_p+=dp
    w.paid_l+=dl
    w.net_kin+=de
    if w.step%4==0:
        w.mark()
    return torch.stack((dp.norm(dim=1),dl.norm(dim=1),de),1)


def clone_state(w):
    if w.step!=T or w.events or w.net is None:
        raise ValueError("Expected a step-80 predictive state before actuation")
    return {k:getattr(w,k).clone() for k in DYNAMIC}


def validate(m,p,est,state):
    b=len(p["x"])
    m.validate(p)
    if set(p)!=set(PUBLIC) or set(est)!=set(BELIEF) or set(state)!=set(DYNAMIC):
        raise ValueError("Extra or missing fields")
    if est["absent"].dtype!=torch.bool or state["live"].dtype!=torch.bool:
        raise ValueError("Topology type mismatch")
    if any(v.device!=m.device for row in (est,state) for v in row.values()):
        raise ValueError("Device mismatch")
    absent=torch.zeros_like(state["live"])
    absent[:,m.edges]=est["absent"]
    a=state["first"]
    checks=[torch.equal(state["live"],a==END+1),torch.equal(a==0,absent),
            not bool(((a<0)|((a>T)&(a!=END+1))|(a!=a.floor())).any()),
            state["neighbors"].shape==(b,m.e,4,5),state["x"].shape==(b,m.n,3),
            state["v"].shape==(b,m.n,3),state["fault"].sum().item()==0,
            float(state["res"].max())<=2.e-5]
    if not all(checks):
        raise ValueError("Inconsistent topology, history, or physics ledger")
    for k in ("prob","uncertain","material","sd"):
        u=est[k]
        if u.shape!=(b,len(m.core) if k in ("sd","material") else len(m.edges)) or not bool(((u>=0)&(u<=1)).all()):
            raise ValueError("Bad posterior: "+k)
    if not all(bool(v.isfinite().all()) for v in state.values()):
        raise ValueError("Non-finite state")


def restore(m,p,est,net,state,check=True):
    if net is None:
        raise ValueError("Prediction weights required")
    if check:
        validate(m,p,est,state)
    w=m.world(p,net,est["material"],est["absent"])
    for k in DYNAMIC:
        actual=state[k]
        expected=getattr(w,k)
        if expected is not None and (expected.shape!=actual.shape or expected.dtype!=actual.dtype):
            raise ValueError("State format mismatch: "+k)
        setattr(w,k,actual.clone())
    w.step=T
    w.frames={}
    w.mark()
    return w


def model_hash(net):
    return checksum({k:numpy(v) for k,v in net.state_dict().items()})


def encode(m,p,est,state,app):
    validate(m,p,est,state)
    z=dict(schema=np.array(SCHEMA),seed=np.array(app.seed),step=np.array(T),shape=np.array(m.shape),
           cut=np.array(m.cut),ids=numpy(m.keep),a=numpy(m.a),b=numpy(m.b),
           network=np.array(model_hash(solid(app))))
    for key,d in (("public",p),("belief",est),("state",state)):
        z.update({key+"_"+k:numpy(v) for k,v in d.items()})
    z["digest"]=np.array(checksum(z))
    return z


def decode(app,z):
    if str(z["schema"])!=SCHEMA or int(z["seed"])!=app.seed or int(z["step"])!=T:
        raise ValueError("Wrong model, format or time")
    if str(z["digest"])!=checksum(z) or str(z["network"])!=model_hash(solid(app)):
        raise ValueError("State or network digest differs")
    m,_,cut=app.primary.domain(z["shape"])
    if bool(z["cut"]):
        m=cut
    for key,u in (("ids",m.keep),("a",m.a),("b",m.b)):
        if not np.array_equal(z[key],numpy(u)):
            raise ValueError("Different node identities or edge endpoints")
    def get(prefix,keys):
        return {k:torch.as_tensor(z[prefix+"_"+k],device=m.device) for k in keys}
    p,est,state=get("public",PUBLIC),get("belief",BELIEF),get("state",DYNAMIC)
    expected=10+len(PUBLIC)+len(BELIEF)+len(DYNAMIC)
    if len(z)!=expected:
        raise ValueError("Unknown field in checkpoint")
    return m,p,est,restore(m,p,est,solid(app),state)


def alter(m,w,arm):
    """Destructive counterfactuals on a new copy only. No production state is patched."""
    if arm in ("keep","unloaded"):
        return
    if arm=="history":
        # Remove earlier samples while preserving the final pre-actuation measurement.
        w.neighbors=w.neighbors[:,:,-1:].expand_as(w.neighbors).contiguous()
        return
    if arm not in ("heal","shuffle","near"):
        raise ValueError(arm)
    broken=(w.first>0)&(w.first<=T)&(m.b<m.bound)
    if arm=="near":
        length,_,_=m.geometry(w.x,w.v,m.a,m.b)
        broken=broken&((length/m.rest-1.).abs()<.035)
    original=w.live
    w.live=w.live|broken
    if arm=="shuffle":
        # Move the same sequence of break times to spatially permuted, initially eligible edges.
        eligible=(w.first>0)&(m.b<m.bound)
        rank=torch.arange(m.e,device=m.device).expand_as(broken)
        order=rank.masked_fill(~eligible,m.e).argsort(dim=1,stable=True)
        n=eligible.sum(1,keepdim=True)
        move=(rank+n//2)%n.clamp_min(1)
        source=order.gather(1,torch.where(rank<n,move,rank))
        shifted=torch.empty_like(w.first).scatter_(1,order,w.first.gather(1,source))
        w.first=shifted
        w.live=shifted> T
        assert torch.equal(w.live.sum(1),original.sum(1))
    else:
        w.first=torch.where(broken,END+1.,w.first)
    return broken.sum(1)


def suffix(m,w,controls):
    if w.step!=T or not set(controls).issubset({80,112}):
        raise ValueError("Expected the registered post-impact interface")
    logs=[]
    old=w.first.clone()
    for at,dv in sorted(controls.items()):
        if w.step<at:
            w.advance(at)
        logs.append(jump(w,dv))
    w.advance(END)
    frames=[w.frames[k] for k in range(T+4,END+1,4)]
    x,v,kin=[torch.stack(row,1) for row in zip(*frames)]
    if w.fault.any() or float(w.res.max())>2.e-5 or not (torch.isfinite(x).all()&torch.isfinite(v).all()&torch.isfinite(w.res).all()):
        raise RuntimeError(("World constraints",w.fault.tolist(),w.res.tolist()))
    assert torch.equal(w.first[old<=T],old[old<=T])
    assert torch.equal(w.live,w.first>END)
    return dict(x=x,v=v,energy=kin,first=w.first,anchor=old,impulse=w.impulse,hit=w.hit,
                jumps=torch.stack(logs,1) if logs else kin.new_zeros(len(x),0,3),
                residual=w.res,violations=w.fault,work=w.work,correction=w.net_kin)


def sequential(m,p,est,net):
    w=m.world(p,net,est["material"],est["absent"])
    w.advance(T)
    return w


@torch.no_grad()
def resume(app,path,loaded=True):
    z=load(path)
    m,p,est,w=decode(app,z)
    y=suffix(m,w,drive(m,p) if loaded else {})
    return dict(y,parent_digest=z["digest"])


if __name__=="__main__":
    raise SystemExit("Use run22.py to load the verified parent before importing this module.")
