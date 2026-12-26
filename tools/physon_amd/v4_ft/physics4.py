"""Causal measured inputs and fixed geometry/servo constraints. No learned v0.3 layers."""
import torch
import core32 as C

LAGS=(15,11,7,5,3,2,1,0)
MEMORY=16
NODE_FRAME=24
EDGE_FRAME=6


def prepare_mesh(m):
    if hasattr(m,"neighbors4"):
        return m
    m.safe_inc=m.inc.clamp_max(m.e-1)
    m.slot_ok=m.inc<m.e
    nodes=torch.arange(m.n,device=m.device)[:,None]
    m.neighbors4=torch.where(m.slot_ok,m.s[m.safe_inc]+m.d[m.safe_inc]-nodes,nodes)
    m.reorder=m.block.flatten().argsort()
    m.ids=torch.arange(m.n,device=m.device)
    m.time_axis=torch.arange(16,device=m.device)
    m.taps=torch.tensor(LAGS,device=m.device)
    m.dirfeat=torch.stack((m.rest*.5,m.dir0[:,0].square()-m.dir0[:,1].square(),2*m.dir0[:,0]*m.dir0[:,1]),1)
    return m


def inputs(d,at):
    assert at in (76,128)
    first=d["first"]
    # Never pass future event times, high-frequency velocities, forces, or material identity.
    obs=dict(x=d["x"][:,:at+1:4].contiguous(),damage=d["damage"][:,:at+1:4].contiguous(),
             first=torch.where(first<=at,first,257))
    controls={k:d[k] for k in ("A","axis","rate","ramp")}
    return obs,controls


def plan(m,u):
    assert set(u)=={"A","axis","rate","ramp"}
    t=torch.arange(257,device=m.device,dtype=torch.float32)*.03
    amp=u["rate"][:,None]
    ramp=u["ramp"][:,None]
    phase=(t/ramp).clamp_max(1.)
    eps=amp*phase
    v=s=torch.zeros_like(amp[:,0])
    history=[s]
    for a in eps[:,1:].unbind(1):
        v=(v+.03*(4.*(a-s)-.6*v))*(1.-.35*.03)
        s=s+.03*v
        history.append(s)
    scale=torch.stack(history,1)
    vel=torch.diff(scale,dim=1,prepend=scale[:,:1])/.03
    f=scale[:,::4]
    ph=phase[:,::4]
    A=u["A"]
    p=torch.stack((u["rate"]*10,A[:,0,0],A[:,1,1],A[:,0,1],u["ramp"]/6),-1)
    clock=torch.cat((torch.stack((f*10,torch.diff(f,dim=1,prepend=f[:,:1])*100,ph,
                                  (ph>=1).float(),amp*(1-ph)*10),-1),p[:,None].expand(-1,65,-1)),-1)
    return dict(axis=u["axis"],clock=clock,scale=scale,vel=vel,eps=eps)


def support(m,mask):
    return m.sum_to_nodes(mask.float())/m.degree


def frame_inputs(m,c,x,x1,x2,live,frame):
    """Only frame samples at or before frame. No look-ahead velocities."""
    k=4*frame
    axis=c["axis"]
    def residual(y,j):
        return y-m.ref-c["scale"][:,j,None,None]*axis
    pos=residual(x,k)
    dr=pos-residual(x1,k-4)
    accel=dr-(residual(x1,k-4)-residual(x2,k-8))
    s,u=m.geometry(x)
    eq=m.scatter((s*live*2.)[...,None]*u)
    a=m.sum_to_nodes(torch.stack((live.float(),s*live),-1))/m.degree[None,:,None]
    features=torch.cat((pos*55.,dr*1000.,accel*650.,eq*15.,
                        (1.-a[:,:,:1])*4.,a[:,:,1:]*30.,
                        m.ref[None].expand(len(x),-1,-1)/20.,axis/20.,
                        c["clock"][:,frame,None].expand(-1,m.n,-1)),-1)
    return features.clamp(-12.,12.)


def static_inputs(m,c,obs,at):
    """Local measurements at initialization. They are not changed by a prediction."""
    x=obs["x"]
    a,b,p=x[:,-1],x[:,-2],x[:,-3]
    st,u=m.geometry(a)
    old,u0=m.geometry(b)
    d=obs["damage"][:,-1].float()
    prev=obs["damage"][:,-2].float()
    vel=(a-b)/.12
    opening=((vel[:,m.d]-vel[:,m.s])*u).sum(-1)
    accel=(a-2*b+p)/(.12**2)
    ref=m.scatter((2.*old*(obs["first"]>at-4))[...,None]*u0)
    residual=accel-4*(m.ref+c["eps"][:,at-4,None,None]*c["axis"]-b)+.95*(a-p)/.24-ref
    stress=((residual[:,m.s]-residual[:,m.d])*u0).sum(-1)
    gain=(d-prev).clamp_min(0.)
    # A local measurement of softening onset, never an externally imposed decision.
    onset=(.625*old+.375*st-gain/.3)/.55
    onset=torch.where(gain>1.e-6,(onset-.072)*60.,0.)
    axis=c["axis"]
    drive=((axis[:,m.d]-axis[:,m.s])*m.dir0).sum(-1)/m.rest
    geom=m.dirfeat
    base=torch.stack((st*20.,opening*30.,d*100.,gain*300.,onset,(gain>1.e-6).float(),
                      stress*8.,geom[:,0].expand_as(st),drive,
                      geom[:,1].expand_as(st),geom[:,2].expand_as(st),(st-old)*200.),-1)
    return base.clamp(-10.,10.),vel


def material_sequence(m,obs,at):
    # Only the measured prefix is admissible evidence. taps run from oldest to newest.
    end=at//4
    x=obs["x"]
    seq=[]
    for lag in LAGS:
        t=end-lag
        s=m.geometry(x[:,t])[0]
        t0=m.geometry(x[:,t-1])[0]
        d=obs["damage"][:,t].float()
        past=obs["damage"][:,t-1].float()
        dd=(d-past).clamp_min(0.)
        hint=(.625*t0+.375*s-dd/.3)/.55
        hint=torch.where(dd>1.e-6,(hint-.072)*60.,0.)
        seq.append(torch.stack((s*20.,(s-t0)*200.,d*100.,dd*300.,(dd>1.e-6).float(),hint),-1))
    return torch.stack(seq,2).clamp(-10.,10.)


def current(m,c,x,v,k,s,u,live,peak):
    deg=support(m,live)
    ax=c["axis"]
    pos=x-m.ref-c["scale"][:,k,None,None]*ax
    dv=v-c["vel"][:,k,None,None]*ax
    info=c["clock"][:,k//4]
    ctl=torch.stack((c["eps"][:,k]*12.,info[:,2],info[:,4]),1)
    node=torch.cat((pos*55.,dv*50.,(1.-deg[...,None])*4.,ctl[:,None].expand(-1,m.n,-1)),2)
    rv=v[:,m.d]-v[:,m.s]
    op=(rv*u).sum(-1)/m.rest
    sh=(rv[...,0]*u[...,1]-rv[...,1]*u[...,0]).abs()/m.rest
    l,r=deg[:,m.s],deg[:,m.d]
    edge=torch.stack((s*20.,op*40.,sh*40.,(2.-l-r)*3.,(l-r).abs()*3.,
                      ctl[:,0,None].expand_as(s),ctl[:,1,None].expand_as(s),info[:,5,None].expand_as(s),
                      peak*16.,(s-peak)*180.,(s-.055)*40.,op*s*400.),-1)
    return node.clamp(-10.,10.),edge.clamp(-10.,10.)


def initial_peak(m,obs,velocity):
    x=obs["x"]
    high=m.geometry(x[:,-1]-.03*velocity)[0].clamp_min(0.)
    for a in x[:,:-1].unbind(1):
        high=torch.maximum(high,m.geometry(a)[0])
    return high


def integrate(m,c,x,v,k,st,u,stiff,mask):
    pair=(st*stiff*mask)[...,None]*u
    force=m.scatter(pair)
    ext=4.*(m.ref+c["eps"][:,k+1,None,None]*c["axis"]-x)-.6*v
    nxt=(v+.03*(force+ext))*(1.-.35*.03)
    return x+.03*nxt,nxt,force,ext,pair
