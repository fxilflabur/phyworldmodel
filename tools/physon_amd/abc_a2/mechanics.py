"""Sealed FT2 world interface and an independent, position-driven reference.
Only public prefix tensors cross from make() to observe(). SI units are not assumed.
"""
import io, math
import torch
import numpy as np
from trial import BASE, rng, STEPS
from pd_reference_v4 import Peridynamic2DV4
import core32, physics4 as P, world4 as F
from transformer4 import decode, FULL

NATIVE = 128
DT = 0.03
GAMMA = 1 - .35*DT
TOL = 32*torch.finfo(torch.float32).eps


def mesh():
    F.strict()
    with np.load(BASE/"mesh.npz",allow_pickle=False) as ar:
        m=P.prepare_mesh(core32.Mesh("cuda",{k:ar[k] for k in ("x0","src","dst","rest")}))
    m.src,m.dst,m.nb,m.side=m.s,m.d,m.e,40
    m.xm,m.ym=((m.x0[m.s]+m.x0[m.d])*.5).T
    m.border=(m.ref.abs().amax(1)>=18.5)[None,:,None]
    return m


def layout(m,split,start,n):
    # Every index has its own RNG. Batch size or partition does not change a source.
    mats=[]; modes=[]; notch=[]; ks=[]; cs=[]; drive=[]; left=[]; right=[]; pulses=[]
    for i in range(start,start+n):
        g=rng(split,i)
        mode=i%4
        modes.append(mode)
        th=g.uniform(-.62,.62)+g.choice([0.,math.pi/2])
        t=(0.,math.pi/2,0.,th)[mode]
        ct,st=math.cos(t),math.sin(t)
        rot=np.array([[ct,-st],[st,ct]])
        mats.append(np.eye(2)*.82 if mode==2 else rot@np.diag([1.,-.2])@rot.T)
        amp=g.uniform(.018,.030) if split=="low" else g.uniform(.056,.082)
        drive.append([amp,g.uniform(4.2,6.8)])
        if mode<2:
            u,v=g.choice([-1.,1.]),g.uniform(.32,.68)
            if mode==1:
                u,v=v,u
            a=g.uniform(-.35,.35)
        else:
            u,v=g.uniform(.35,.65,2)
            a=g.uniform(-math.pi/2,math.pi/2) if mode==2 else th+math.pi/2+g.uniform(-.25,.25)
        notch.append((u,v,g.uniform(.2,.4),a))
        k0,c0=g.uniform(.9,1.1),.095*g.uniform(.66,.85)
        sigma=.25
        ks.append(2*k0*(1.+sigma*g.uniform(-1,1,m.e)))
        cs.append(c0*(1.+sigma*g.uniform(-1,1,m.e)))
        # Two mirror patches. Offset and width extrapolations have separate streams.
        offset=int(g.integers(10,30)) if split!="place" else int(g.choice([4,5,34,35]))
        x=int(g.integers(5,10))
        left.append([x,offset]);right.append([39-x,offset])
        length=int(g.choice([8,12,16])) if split!="width" else int(g.choice([5,24]))
        angle=g.uniform(-math.pi,math.pi)
        impulse=g.uniform(.115,.215) if split!="low" else g.uniform(.002,.006)
        pulses.append([length,impulse,math.cos(angle),math.sin(angle)])
    def asfp(x):
        return torch.as_tensor(np.array(x,dtype=np.float32),device=m.device)
    rate,ramp=asfp(drive).T.contiguous()
    A=asfp(mats)
    u=dict(A=A,rate=rate,ramp=ramp,axis=torch.einsum("nj,bkj->bnk",m.ref,A))
    init=Peridynamic2DV4._build_notch_masks(m,*np.array(notch).T,np.asarray(modes))
    def patch(centers):
        return (m.x0[None]-asfp(centers)[:,None]).abs().amax(-1)<=1
    l,r=patch(left),patch(right)
    length,impulse,dx,dy=asfp(pulses).T
    s=torch.arange(1,NATIVE+1,device=m.device)[None].float()
    weight=torch.sin(math.pi*s/(length[:,None]+1)).square()*(s<=length[:,None])
    weight/=weight.sum(1,keepdim=True)
    push=weight[...,None]*impulse[:,None,None]*torch.stack((dx,dy),1)[:,None,:]/DT
    settings=dict(l=l,r=r,push=push,off=~(l|r|m.border[:,:,0]),length=length)
    return u,settings,dict(k=asfp(ks),crit=asfp(cs),init=init)


def drive(m,plan,settings,at,arm="load",clamp=False):
    assert arm in ("load","unload","left","right")
    mask=m.border.float() if clamp else torch.ones_like(m.border,dtype=torch.float32)
    n=len(plan["axis"])
    eps=plan["eps"][:,at+1:at+NATIVE+1]
    if arm=="unload":
        phase=(torch.arange(1,NATIVE+1,device=m.device).float()/48.).clamp_max(1)
        eps=plan["eps"][:,at,None]*(1.-phase.square()*(3.-2.*phase))
    on=settings["l" if arm=="left" else "r"] if arm in ("left","right") else torch.zeros(n,m.n,dtype=torch.bool,device=m.device)
    return dict(mask=mask,eps=eps,push=settings["push"],patch=on[...,None],at=at,arm=arm,clamp=clamp)


def external(m,c,h,x,v,j):
    if h is None:
        return 4.*(m.ref+c["eps"][:,j+1,None,None]*c["axis"]-x)-.6*v
    goal=m.ref+h["eps"][:,j,None,None]*c["axis"]
    return (4.*(goal-x)-.6*v)*h["mask"]+injection(h,j)


def injection(h,j):
    u=h["patch"]*h["push"][:,j,None,:]
    if "second" in h:
        u=u+h["second"]*h["pulse2"][:,j,None,:]
    return u


def advance_ref(m,c,z,truth,steps,control=None):
    # Autonomous reference. Never uses any network function or predicted first-hit table.
    x,v,first,dmg=z["x"],z["v"],z["first"],z["damage"]
    k0=z["k"]
    n=len(x)
    xp=x.new_empty(n,steps+1,m.n,2)
    vp=torch.empty_like(xp)
    dp=x.new_empty(n,steps//4+1,m.e,dtype=torch.float16)
    xp[:,0],vp[:,0],dp[:,0]=x,v,dmg
    peak=x.new_zeros(n,m.e)
    check=x.new_zeros(3)
    for j in range(steps):
        k=k0+j
        st,unit=m.geometry(x)
        live=first>k
        mag=st*truth["k"]*live
        force=m.scatter(mag[...,None]*unit)
        ext=external(m,c,control,x,v,j)
        v1=(v+DT*(force+ext))*GAMMA
        check=torch.maximum(check,F.balance(x,v,force,ext,v1))
        x=x+DT*v1
        v=v1
        growth=(st-truth["crit"]*.55).clamp_min(0)*(.075)
        dmg=torch.where(live,(dmg+growth).clamp_max(1.),dmg)
        gone=live&((st>truth["crit"])|(dmg>=1.))
        first=torch.where(gone,k+1,first)
        dmg=torch.where(gone,1.,dmg)
        peak=torch.maximum(peak,st)
        xp[:,j+1],vp[:,j+1]=x,v
        if (j+1)%4==0:
            dp[:,(j+1)//4]=dmg
    assert torch.isfinite(xp).all() and torch.isfinite(vp).all() and float(check.max())<=TOL
    return dict(x=xp,v=vp,first=first,damage=dp,peak=peak,final_d=dmg,residual=check)


@torch.no_grad()
def make(m,split,start,n,at):
    assert at in STEPS
    u,settings,truth=layout(m,split,start,n)
    c=P.plan(m,u)
    cut=truth["init"]
    init=dict(x=m.ref.expand(n,-1,-1).contiguous(),v=m.ref.new_zeros(n,m.n,2),damage=cut.float(),
              first=torch.where(cut,0,257).to(torch.int16),k=0)
    p=advance_ref(m,c,init,truth,at)
    obs=dict(x=p["x"][:,::4].contiguous(),damage=p["damage"],first=p["first"])
    z=dict(x=p["x"][:,-1].contiguous(),v=p["v"][:,-1].contiguous(),first=p["first"],damage=p["final_d"],k=at)
    F.check_view(obs,u,at)
    return obs,u,c,settings,truth,z


def observe(m,net,obs,u,at):
    F.check_view(obs,u,at)
    c=P.plan(m,u)
    base,v=P.static_inputs(m,c,obs,at)
    frame=at//4
    x=obs["x"][:,-1].contiguous()
    initial=obs["first"]>at
    return dict(k=at,at=at,x=x,v=v,old=x,older=obs["x"][:,-2].contiguous(),first=obs["first"].clone(),
                initial=initial,peak=P.initial_peak(m,obs,v),base=base,
                mat=net.encode_prefix(P.material_sequence(m,obs,at),FULL),
                window=F.initial_history(m,c,obs,frame),haz=x.new_zeros(len(x),m.e),
                damage=obs["damage"][:,-1].float(),time=None)


def features(m,c,h,x,v,j):
    # Only physical controls for the current step, no future records.
    applied=injection(h,j)
    on=h["mask"].expand(len(x),m.n,1)
    target_diff=(h["eps"][:,j]-c["eps"][:,h["at"]+j+1])[:,None,None]*c["axis"]
    signal=[applied,on-1.,target_diff]
    if "second" in h:
        early=h["patch"]*h["history1"][:,j,None,:]
        late=h["second"]*h["history2"][:,j,None,:]
        signal.extend((early,late))
    return torch.cat(signal,-1).clamp(-3.,3.)


def transition(m,c,h,net,z,access="base",time=None,mat=None):
    k=z["k"]
    x,v,peak=z["x"],z["v"],z["peak"]
    live=z["live"]
    st,unit=m.geometry(x)
    nodes,edges=P.current(m,c,x,v,k,st,unit,live,peak)
    if access in ("act","masked","joint","single","full"):
        local=features(m,c,h,x,v,k-z["at"])
        if access=="act":local=local[...,:5]
        nodes=torch.cat((nodes,local if access!="masked" else torch.zeros_like(local)),2)
    pred=net.transition(m,z["time"] if time is None else time,z["mat"] if mat is None else mat,
                        z["base"],nodes,edges,live,m.pieces(live),FULL)
    return pred,st,unit


def state_bytes(z,c,h):
    buf=io.BytesIO()
    torch.save((z,c,h),buf)
    buf.seek(0)
    return torch.load(buf,weights_only=True,map_location="cuda")


def frame(m,c,z):
    k=z["k"]
    if k%4:
        return
    if k>z["at"]:
        token=P.frame_inputs(m,c,z["x"],z["old"],z["older"],z["live"],k//4)
        z["window"]=torch.cat((z["window"][:,1:],token[:,None]),1)
        z["older"],z["old"]=z["old"],z["x"]
    z["flags"]=(m.time_axis[None]+k//4-15>z["at"]//4).expand(len(z["x"]),-1)


@torch.no_grad()
def rollout(m,c,h,z,net,limit,*,access="base",record=False,schedule=None,oracle_k=None,
            correct=None,monitor=None,stop=NATIVE,checkpoint=(),visit=None):
    """Alternative histories can only enter through an explicit diagnostic override."""
    z=dict(z)
    at=z["at"]
    offset=z["k"]-at
    assert 0<=offset and offset+stop<=NATIVE
    n=len(z["x"])
    xp=z["x"].new_empty(n,stop+1,m.n,2)
    vp=torch.empty_like(xp)
    xp[:,0],vp[:,0]=z["x"],z["v"]
    check=xp.new_zeros(3)
    bad=torch.zeros(4,device=m.device,dtype=torch.long)
    for segment in range(stop):
        j=offset+segment
        if j in checkpoint:
            z,c,h=state_bytes(z,c,h)
        k=z["k"]
        assert k==at+j
        old_first=z["first"]
        live=z["initial"] if record else old_first>k
        z["live"]=live
        x,v=z["x"],z["v"]
        if oracle_k is None:
            frame(m,c,z)
            if k%4==0:
                z["time"]=net.encode_frame(z["window"],z["flags"],FULL)
            if visit is not None:
                visit(z,j)
            raw,st,unit=transition(m,c,h,net,z,access)
            stiff,dh,inc=decode(raw,st,z["peak"],net.law)
            if correct is not None:
                stiff,dh,inc=correct(z,st,raw,stiff,dh,inc)
            z["haz"]=z["haz"]+dh*z["initial"]
            z["peak"]=torch.maximum(z["peak"],st)
        else:
            assert schedule is not None
            st,unit=m.geometry(x)
            stiff=oracle_k
            inc=0.
        pair=(st*stiff*live)[...,None]*unit
        force=m.scatter(pair)
        ext=external(m,c,h,x,v,j)
        nxt=(v+DT*(force+ext))*GAMMA
        check=torch.maximum(check,F.balance(x,v,force,ext,nxt))
        if schedule is None:
            proposal=(old_first>k)&((z["haz"]>=limit)|(z["damage"]+inc>=1.))
        else:
            proposal=(schedule==k+1)
        z["first"]=torch.where(proposal,k+1,old_first)
        broken=z["first"]<=k+1
        updated=torch.where(broken,1.,(z["damage"]+inc).clamp_max(1.))
        bad[0]+=((~live)&pair.ne(0).any(-1)).sum()
        bad[1]+=(updated<z["damage"]).sum()
        bad[2]+=((old_first<=k)&~broken).sum()
        bad[3]+=(broken&(updated!=1.)).sum()
        z["damage"]=updated
        z["v"]=nxt
        z["x"]=x+DT*nxt
        z["k"]=k+1
        if monitor is not None:
            monitor(j,x,v,force,ext,nxt,st,stiff,live,broken)
        xp[:,segment+1],vp[:,segment+1]=z["x"],nxt
    out=dict(x=xp,v=vp,first=z["first"],damage=z["damage"],haz=z["haz"],residual=check,violations=bad,state=z)
    out["finite"]=torch.isfinite(xp).all()&torch.isfinite(vp).all()&torch.isfinite(z["haz"]).all()&torch.isfinite(z["damage"]).all()
    return F.safe(out)


def equal(reference,other,keys=("x","v","first")):
    for k in keys:
        if not torch.equal(reference[k],other[k]):
            raise AssertionError((k,float((reference[k].float()-other[k].float()).abs().max())))
    return True


def metrics(z,ref,first0):
    xp=(z["x"][:,4::4]-ref["x"][:,4::4]).norm(dim=-1).mean(-1)
    vp=(z["v"][:,4::4]-ref["v"][:,4::4]).norm(dim=-1).mean(-1)
    pred=(first0==257)&(z["first"]<=256)
    truth=(first0==257)&(ref["first"]<=256)
    delta=.5*(z["v"][:,-1].square().sum(-1).mean(1)-ref["v"][:,-1].square().sum(-1).mean(1))
    return dict(pos=xp[:,-1],vel=vp[:,-1],mean_pos=xp.mean(1),mean_vel=vp.mean(1),ke=delta.abs(),signed_ke=delta,
                tp=(pred&truth).sum(-1),fp=(pred&~truth).sum(-1),fn=(truth&~pred).sum(-1))


def export(block,**meta):
    keys=list(block)
    raw=torch.stack([block[k].double() for k in keys],1).cpu().numpy()
    assert np.isfinite(raw).all()
    return [dict(**meta,case=i+meta["offset"],load=(i+meta["offset"])%4,**dict(zip(keys,vs.tolist()))) for i,vs in enumerate(raw)]
