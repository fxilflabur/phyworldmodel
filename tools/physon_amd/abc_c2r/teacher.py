"""Private numerical reference. Student modules do not import this file."""
import torch
import numpy as np
from trial import rng
from plate import H

HIDDEN=("width","both","test","place")
GEOMETRY=("place","both")


def sources(m,split,start,n):
    assert (m.width==12)==(split in GEOMETRY)
    rows=[];fluct=[];prog=[];noise=[]
    for i in range(start,start+n):
        g=rng(split,i)
        law=((6 if split in ("test","place") else 4)+i%2) if split in HIDDEN else i%4
        gap=g.choice([-2.,0.,2.]) if split in GEOMETRY else g.choice([-1.,1.])
        notch=int(g.integers(3,6) if split in GEOMETRY else g.integers(1,4))
        side=g.choice([-1.,1.])
        peak=g.uniform(.0375,.046)
        probe=g.uniform(.006,.011) if split=="low" else g.uniform(.039,.083)
        rows.append([law,gap,notch,side,peak,probe,g.uniform(3.80,4.20),g.uniform(.078,.083),g.uniform(.72,1.34)])
        fluct.append(g.uniform(-1.,1.,(2,m.e)))
        noise.append(g.normal(0.,.002,(H,2)))
        # The scalar public command and equal maximum field are common to both spatial histories.
        a=np.zeros((6,H,2),np.float32)
        wave=np.array([.2,.65,1.,.4,0.] if i%3==1 else [.5,1.,.5,0.,0.],dtype=np.float32)
        perm=g.permutation(6)
        a[0,:28,0]=1.;a[0,:2,0]=(.5,1.);a[0,28,0]=.5
        a[1,perm[0]*5:perm[0]*5+5,0]=wave
        for j in range(6):
            a[2:,j*5:j*5+5,0]=wave
            if j!=perm[0]:
                sign=1. if j==perm[1] else -1.
                a[4,j*5:j*5+5,1]=wave*sign
                a[5,j*5:j*5+5,1]=-wave*sign
        a[2,:30,1]=np.roll(a[4,:30,1],10)
        prog.append(a)
    ts=lambda a:torch.as_tensor(np.asarray(a,dtype=np.float32),device=m.device)
    law,gap,notch,side,peak,probe,k,c,alpha=ts(rows).T
    jitter=ts(fluct)
    broken=(side[:,None]*m.mids[:,0]>(m.width-1)/2-notch[:,None])&((m.mids[:,1]-gap[:,None]).abs()<.10)
    assert broken.any(1).all()
    return dict(law=law.long(),live=~broken,peak=peak,probe=probe,k=k[:,None]*(1.+.04*jitter[:,0]),
                crit=c[:,None]*(1.+.03*jitter[:,1]),rate=alpha[:,None],program=ts(prog),noise=ts(noise))


def step(pr,q,old,st,dt):
    # All effects are irreversible but only some depend on the order of exposures.
    a=st.clamp(0.,.16)/.05
    b=old.clamp(0.,.16)/.05
    up=(a-b).clamp_min(0.)
    z2=(a.square()-b.square()).clamp_min(0.)
    z4=(a.pow(4)-b.pow(4)).clamp_min(0.)
    z3=(a.pow(3)-b.pow(3)).clamp_min(0.)
    cut=lambda r:((r-.38).clamp_min(0.)/.62).square()
    selected=(cut(a)-cut(b)).clamp_min(0.)
    mix=.42*z2+.58*selected
    order=(1.+.7*q)*(.45*z2+.55*z4)+.5*up*(up/dt).clamp_max(2.)+.012*dt*a.square()
    law=pr["law"][:,None]
    inc=torch.where(law==0,z2,torch.where(law==1,z4,torch.where(law==2,.68*z3+.056*dt*a.square(),
                    torch.where(law==3,selected,torch.where(law==4,mix,order)))))
    # C2R: two additional, unseen non-polynomial local laws.
    def sat(z):
        return 1.7*(1.-torch.exp(-1.1*z.pow(2.75)))
    cap=(sat(a)-sat(b)).clamp_min(0.)/(1.+.65*q)+.025*dt*a.square()
    soft=up*(1.+1.5*torch.sigmoid(9.*((a+b)*.5-.74)))+.026*dt*torch.log1p(a.square())
    inc=torch.where(law==6,cap,torch.where(law==7,soft,inc))
    return q+.112*inc*pr["rate"]


def properties(pr,q):
    law=pr["law"][:,None]
    d=1.-torch.exp(-q)
    alternate=q/(1.+.87*q)
    d=torch.where(law==4,alternate,d)
    sens=torch.where(law==6,.41,torch.where(law==7,.53,.49))
    k=pr["k"]*(1.-sens*d).clamp_min(.48)
    loss=torch.where(law==5,.33*d+.25*d.square(),.46*d)
    c=pr["crit"]*(1.-loss).clamp_min(.70)
    return k,c


@torch.no_grad()
def observe(m,split,start,n):
    z=sources(m,split,start,n)
    pr={k:t.repeat_interleave(6,0) for k,t in z.items() if k in ("k","crit","rate","law")}
    live=z["live"].repeat_interleave(6,0)
    p=z["program"].flatten(0,1)
    amp=z["peak"].repeat_interleave(6)[:,None,None]
    shape=p[:,:,0,None]-.43*p[:,:,1,None].abs()+.82*p[:,:,1,None]*m.ref[:,0]/(m.width-1)
    x=m.ref[None,None]+(amp*shape)[...,None]*m.axis
    r,unit=m.geometry(x.flatten(0,1))
    r=r.view(n*6,H,m.e)*live[:,None]
    unit=unit.view(n*6,H,m.e,2)
    q=torch.zeros_like(pr["k"])
    old=torch.zeros_like(q)
    top=m.top
    traces=[];margin=[]
    for j in range(H):
        q=step(pr,q,old,r[:,j],1.)
        k,c=properties(pr,q)
        margin.append((c-r[:,j]).amin())
        force=m.scatter((k*r[:,j])[...,None]*unit[:,j])
        traces.append(-force[:,top,1].reshape(n*6,2,-1).mean(2))
        old=r[:,j]
    assert float(torch.stack(margin).min())>0
    pr["q"]=q
    force=torch.stack(traces,1)+z["noise"].repeat_interleave(6,0)
    view=dict(live=live,r=r,control=p[:,:,0]*amp[:,:,0],force=force,probe=z["probe"].repeat_interleave(6))
    assert (r[:,-2:]==0).all()
    peak=r.view(n,6,H,-1).amax(2)
    assert (peak[:,4]==peak[:,5]).all() and (peak[:,1]==peak[:,3]).all()
    assert (view["control"].view(n,6,H)[:,4]==view["control"].view(n,6,H)[:,5]).all()
    return view,pr


def labels(pr):
    # Standardized independent virtual tensile sweeps. Fit/dev loss only.
    q=pr["q"]
    start=torch.zeros_like(q)
    targets=[]
    for j in range(9):
        if j:
            r=torch.full_like(q,.02*j)
            q=step(pr,q,start,r,1.28)
            start=r
        k,c=properties(pr,q)
        targets.append(torch.stack((k,c),2))
    return torch.stack(targets,-2)
