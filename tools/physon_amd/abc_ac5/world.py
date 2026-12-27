"""Shared FT19 / FT10 state boundary. The identity never includes privileged fields."""
import sys,io,hashlib,json,copy
from functools import lru_cache
from pathlib import Path
import torch,numpy as np
from trial import W,TRANSFER,TRANSFER_LOCK,SEEDS,now,digest,profile,read,S
from transfer20 import Transfer,checksum,array

CORE=("material","sd","prob","absent","uncertain")
PUBLIC=("x","v","shell","mass","materials")
SHAPES={"default":(6,5,5),"width":(8,5,5),"both":(8,6,5),"mesh":(7,7,7),"fine":(6,6,6),
        "extra":(7,5,5),"jointdev":(8,6,5)}
LEVELS=(.65,1.35)
PULSE=(20,44,68,96)
REQUEST=("strike","oblique","bend","twist","cycle","shear")
SECOND=("coast","brake","augment")


@lru_cache(2)
def runtime(seed):
    assert seed in SEEDS
    import transfer20
    assert Path(transfer20.__file__).resolve()==TRANSFER/"transfer20.py"
    api=Transfer(seed,device="cuda",fast=False)
    assert api.meta["lock"]==TRANSFER_LOCK
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    return api


def domain(api,split):
    shape=SHAPES.get(split,SHAPES["default"])
    return api.domain(shape)


def frozen(api,m,rig,p,packets):
    # Equivalent public Transfer.infer interface, kept on the device through the exposure exchange.
    m.validate(p)
    net=api.parent.parent.network(10)
    x=api.mgmt.observe(m,rig,p,net,packets,matched=True)
    field=api.reader.estimate(m,api.model("B"),x,p,api.policy["prior"],api.policy["decode"])
    field["uncertain"]=api.aux.supplemental(m,p,net,x,field,api.model("E"))
    return field,x


def encode(api,m,p,z,signal):
    assert set(z)==set(CORE) and set(p)==set(PUBLIC)
    state=dict(seed=np.array(api.seed),shape=np.array(m.shape),ids=array(m.core_id),a=array(m.u),b=array(m.w),
               step=np.array(0),evidence_through=np.array(96),
               coverage=array(signal[...,3].gt(0.).float().mean((1,2,3))))
    state.update({k:array(v) for k,v in {**p,**z}.items()})
    state["digest"]=np.array(checksum(state))
    return state


def decode(api,state):
    if int(state["seed"])!=api.seed or checksum(state)!=str(state["digest"]):raise ValueError("state digest")
    m,rig,cut=api.domain(state["shape"])
    assert all(np.array_equal(state[k],array(x)) for k,x in (("ids",m.core_id),("a",m.u),("b",m.w)))
    p=api.public(m,{k:state[k] for k in PUBLIC})
    z={k:api.tensor(state[k].copy(),torch.bool if k=="absent" else torch.float32) for k in CORE}
    assert torch.equal(z["absent"],z["prob"]>=api.policy["decode"][1])
    return m,p,z


def packed(a):
    b=io.BytesIO()
    np.savez_compressed(b,**a)
    return b.getvalue()


def unpacked(b):
    with np.load(io.BytesIO(b),allow_pickle=False) as data:return {k:data[k] for k in data.files}


def missing(api,m,p):
    fields=api.reader.default(m,len(p["x"]),api.policy["prior"],api.policy["decode"])
    fields["uncertain"]=torch.zeros_like(fields["prob"])
    return fields


def exchange(z):
    idx=torch.arange(len(z["material"]),device=z["material"].device)^1
    return {k:x[idx] for k,x in z.items()}


def strength(m,w,scale):
    # A latent failure regime affects load-bearing bonds adjacent to or inside the core.
    # The reset survey is subcritical in both regimes. Neither affects stiffness.
    if scale is not None:
        mask=m.mask[m.a]|m.mask[m.b]
        s=torch.as_tensor(scale,device=m.device,dtype=torch.float32).reshape(-1,1)
        w.mat=w.mat.clone()
        w.mat[:,:,1]*=torch.where(mask[None],s,1.)
    return w


def energy(m,w):
    assert torch.isfinite(w.x).all() and torch.isfinite(w.v).all() and torch.isfinite(w.res).all()
    assert not w.fault.any() and float(w.res.max())<=2.e-5,w.res
    assert torch.equal(w.live,w.first>w.step)
    return float(w.res.max())


def record(w):
    # Full causal continuation, including time memory, dead edges and previous external impulses.
    return {k:v for k,v in vars(w).items() if k not in ("m","net")}


def resume(m,net,state):
    from volume13 import Chamber
    w=object.__new__(Chamber)
    w.m=m;w.net=net
    for k,v in state.items():
        if k in ("m","net"):raise ValueError("Invalid state field")
        setattr(w,k,v)
    return w


def state_bytes(w):
    blob=io.BytesIO()
    torch.save(record(w),blob)
    return blob.getvalue()


def restore(w,blob):
    return resume(w.m,w.net,torch.load(io.BytesIO(blob),map_location=w.m.device,weights_only=True))


def fork(w,width=1):
    # Copy mutable accumulators and materialize only newly requested branches.
    n=len(w.x)
    def repeat(t):
        if not torch.is_tensor(t):return t
        if width>1 and t.ndim and t.shape[0]==n:
            return t.repeat_interleave(width,0)
        return t.clone()
    state=record(w)
    data={k:repeat(v) for k,v in state.items() if k not in ("frames","trace","events","fault","res")}
    for k in ("fault","res"):data[k]=state[k].clone()
    data["events"]=[(s,repeat(g)) for s,g in state["events"]]
    data["trace"]=[repeat(g) for g in state["trace"]]
    data["frames"]={s:tuple(repeat(g) for g in triple) for s,triple in state["frames"].items()}
    return resume(w.m,w.net,data)


def rotate(m,p):
    return m.axes(p)


def act(m,p,kind,amplitude):
    from matter16 import lab
    assert kind in ("bend","cycle","twist","shear","draw")
    q=m.ref[:m.bound]
    x,y,z=q.T
    end=x.abs()==x.abs().amax()
    zero=0.*x;edge=x.sign()*end
    if kind=="bend":
        # Balanced transverse impulse, equal net reaction on the interior.
        flip=end.float()-(~end).float()*end.float().mean()/(~end).float().mean()
        v=torch.stack((zero,flip,zero),-1)
    elif kind=="twist":
        v=torch.stack((zero,-edge*z,edge*y),-1)/torch.sqrt((y*y+z*z).amax())
    elif kind=="cycle":v=torch.stack((edge,.10*edge*z,zero),-1)
    elif kind=="shear":v=torch.stack((zero,zero,edge),-1)
    else:v=torch.stack((.9*edge,.3*edge,.1*edge),-1)
    field=torch.zeros_like(p["x"])
    mag=torch.as_tensor(amplitude,device=m.device,dtype=field.dtype).reshape(-1,1,1)
    field[:,:m.bound]=lab(mag*v[None],rotate(m,p))
    return field


def start(m,p,z,net,scale,amp,mode="draw"):
    # Start from rest. The projectile stays outside until an explicit command at step 44.
    initial=dict(p,v=act(m,p,mode,amp))
    w=strength(m,m.world(initial,net,z["material"],z["absent"]),scale)
    w.advance(44)
    energy(m,w)
    return w


def equal(a,b):
    for key in ("x","v","first","live","neighbors","paid_p","paid_l","net_kin","work","impulse"):
        x=getattr(a,key);y=getattr(b,key)
        if not torch.equal(x,y):raise ValueError((key,float((x.double()-y.double()).abs().max())))
    return True


def forcing(m,p,key,scale=1.):
    from matter16 import lab,specimen
    if key in ("strike","oblique"):
        u=specimen(p["v"],m.axes(p))
        if key=="oblique":
            u=u.clone()
            u[:,m.bound:,0]*=.88
            u[:,m.bound:,1]+=.75
            u[:,m.bound:,2]-=.36
        return lab(u,m.axes(p))*scale
    return act(m,p,key,scale*dict(bend=.68,twist=1.15,cycle=.65,shear=.76)[key])


def impulse(w,dv):
    w.assimilate(torch.zeros_like(w.x),dv)


def commit(w,p,key,choice):
    inc=forcing(w.m,p,key)
    impulse(w,inc)
    w.advance(80)
    if choice!="coast":
        d=(-.67 if choice=="brake" else .68)
        impulse(w,d*inc)
    w.advance(96)
    if key=="cycle":impulse(w,-1.15*inc)
    w.advance(160)
    energy(w.m,w)
    return w
