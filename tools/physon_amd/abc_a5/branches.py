"""Branch the genuinely loaded FT10 world, retaining velocity, fracture times, history and work."""
import torch,math
from world import (runtime,domain,energy,act,fork,start,impulse,forcing,commit,REQUEST,SECOND,
                   state_bytes,restore,equal,encode,decode,packed,unpacked,frozen)
from trial import now,SEEDS,S,profile,read,digest,RECORD

PRIMARY=("strike","bend","twist","cycle")
UNSEEN=("oblique","shear")
KEYS=PRIMARY+UNSEEN
ACTIONS=tuple((k,l) for k in KEYS for l in SECOND)
DIM=5


def repeat(p,count):
    return {k:t.repeat_interleave(count,0) for k,t in p.items()}


def basis(m,p):
    from matter16 import lab
    # Signed projection onto five linearly distinct actuator fields. Only known geometry.
    b=len(p["x"])
    a=torch.zeros_like(p["x"]);a[:,:m.bound,0]=-1.
    fields=[lab(a,m.axes(p))]
    for key in ("bend","twist","cycle","shear"):fields.append(act(m,p,key,1.))
    f=torch.stack(fields,1)[:,:,:m.bound]
    return f/f.square().sum((2,3),keepdim=True).clamp_min(1.e-8)


def projection(f,x):
    return (f*x[:,None]).sum((2,3))


def response(w,p):
    # Descriptors for public goals; trajectory distances and support are assessed separately.
    m=w.m;n=len(w.x)
    b=basis(m,p)
    x=w.x[:,:m.bound];v=w.v[:,:m.bound]
    dx=x-p["x"][:,:m.bound]
    passed=(w.first>0)&(w.first<=w.step)&(m.a<m.bound)[None]
    count=passed.sum(1).float()
    fraction=count/float((m.a<m.bound).sum())
    kinetic=.5*(v.square().sum(-1)*w.mass[:,:m.bound]).mean(1)
    extra=torch.stack((fraction,kinetic,w.impulse/m.bound,count,w.work.float()/m.bound),1)
    return torch.cat((projection(b,dx),projection(b,v),extra),1)


def plan(m,p,keys):
    base=torch.stack([forcing(m,p,k) for k in keys],1)
    return base


def precise(w):
    # Keep FT19 and the preloaded 44-step state intact. At the fork a large velocity jump
    # can dwarf the initial momentum scale. Accumulate positions and velocities in FP64.
    assert w.step==44
    for name in ("x","v","mass","neighbors","gap","impulse"):
        setattr(w,name,getattr(w,name).double())
    return w


def share(w,p,keys=KEYS,group=2,inspect=None):
    """All calls start at t=44, first actions fork at 44 and legal continuations only at 80."""
    n=len(w.x)
    assert w.step==44 and w.neighbors.shape[2]==4
    outputs=[];visible=[];pre=[];tests=[];positions=[];velocities=[];broken=[]
    for j in range(0,len(keys),group):
        subset=keys[j:j+group];g=len(subset)
        p1=repeat(p,g)
        drive=plan(w.m,p,subset)
        u=precise(fork(w,g))
        impulse(u,drive.flatten(0,1))
        u.advance(80)
        pre.append(response(u,p1).view(n,g,-1))
        visible.append(u.x.view(n,g,u.m.n,3).clone())
        v=fork(u,3)
        alpha=drive.new_tensor([0.,-.67,.68])
        dv=(drive[:,:,None]*alpha[None,None,:,None,None]).flatten(0,2)
        impulse(v,dv)
        v.advance(96)
        if "cycle" in subset:
            sel=drive.new_tensor([float(k=="cycle") for k in subset])
            change=-1.15*drive*sel[None,:,None,None]
            impulse(v,change.flatten(0,1).repeat_interleave(3,0))
        v.advance(160)
        checks=max(energy(w.m,u),energy(w.m,v))
        tests.append(checks)
        pv=repeat(p1,3)
        outputs.append(response(v,pv).view(n,g*3,-1))
        positions.append(v.x.view(n,g*3,w.m.n,3))
        velocities.append(v.v.view(n,g*3,w.m.n,3))
        broken.append(v.first.view(n,g*3,-1))
        if inspect is not None:inspect(v,pv,j,subset)
        del u,v,pv
    return dict(y=torch.cat(outputs,1).float(),pre=torch.cat(pre,1).float(),signal=torch.cat(visible,1).float(),
                x=torch.cat(positions,1),v=torch.cat(velocities,1),first=torch.cat(broken,1),res=max(tests))


def equivalent(a,b):
    gaps={}
    for key in ("y","x","v","first","signal","pre"):
        gaps[key]=float((a[key]-b[key]).abs().amax())
    assert not gaps["first"] and max(gaps.values())<1.e-5,gaps
    return gaps


def temporal_check(w,p):
    # Verify the original, unbatched function and serializable history as well as the optimized forks.
    start_blob=state_bytes(w)
    prior=restore(w,start_blob)
    k="twist"
    ref=commit(precise(fork(w)),p,k,"brake")
    replica=precise(restore(w,start_blob))
    inc=forcing(w.m,p,k)
    impulse(replica,inc);replica.advance(80)
    mid=state_bytes(replica)
    right=restore(replica,mid)
    impulse(right,-.67*inc);right.advance(160)
    equal(ref,right)
    equal(w,prior)
    return dict(root_bytes=len(start_blob),middle_bytes=len(mid),exact=True)


def camera_feedback(m,rig,p,measured,estimated,packets=None):
    # Only called for the chosen first action in the online trial.
    from grid19 import sample
    from matter16 import specimen
    from rig13 import raster
    if packets is None:packets=raster(rig,measured.contiguous(),80)
    vec,q=sample(rig,estimated,packets,len(m.faces))
    local=specimen(vec,m.axes(p))
    weight=q[...,None]
    count=weight.sum(1).clamp_min(.001)
    mean=(local*weight).sum(1)/count
    power=(local.abs()*weight).sum(1)/count
    spread=(local.square()*weight).sum(1)/count
    side=m.ref[m.faces,0].sign()[None,:,None]
    shear=(local*weight*side).sum(1)/count
    return torch.cat((mean*140.,power*100.,spread*9000.,shear*110.,q.mean(1,keepdim=True)),1).clamp(-6.,6.)


@torch.no_grad()
def benchmark(seed):
    from apparatus import specimen_group
    api=runtime(seed);net=api.parent.parent.network(10)
    a,b,c=specimen_group(api,"probe",0)
    m,rig,cut,p,packets=a
    z,x=frozen(api,m,rig,p,packets)
    w=start(m,p,z,net,None,b[3])
    proof=temporal_check(w,p)
    truth=share(c[1],p,group=2)
    y=truth["y"]
    fields=[dict(action=key,value=y[:,i*3].mean(0).tolist(),
                 motion=y[:,i*3,:5].abs().mean(0).tolist()) for i,key in enumerate(KEYS)]
    print("physical calibration",[(f["action"],[round(v,4) for v in f["value"][:5]],round(f["value"][10],4)) for f in fields],flush=True)
    torch.cuda.empty_cache()
    reference=share(w,p,group=1)
    trials=[]
    for g in (1,2,3):
        # Fixed, distinct slates. No copies of a command for occupancy.
        timing=profile(lambda i:share(w,p,keys=(KEYS[i],KEYS[(i+1)%6],KEYS[(i+3)%6]),group=g),
                       len(w.x)*9,len(w.x),1,3)
        pred=share(w,p,group=g)
        gap=equivalent(reference,pred)
        print("group",g,timing["rate"],timing["peak_mib"],gap,flush=True)
        trials.append(dict(group=g,delta=gap,**timing))
        del pred
    best=max(trials,key=lambda r:r["rate"])["group"]
    return dict(trials=trials,group=best,proof=proof,fields=fields,work_units=sum(q["valid_cases"] for q in trials))
