"""Independent NumPy double-precision cross-check on a development case.
No torch functions or training features are called while integrating.
"""
import numpy as np


def replay(m,case,steps=160):
    x=case["x"].copy().astype("float64")
    v=case["v"].copy().astype("float64")
    cat=case["category"]
    mass=case["mass"].astype("float64")
    materials=case["materials"].astype("float64")[cat]
    # Build the geometry independently from the two original reference lattices.
    ref=m.ref.detach().cpu().double().numpy()
    left,right=np.triu_indices(len(x),k=1)
    support=(left<m.bound)==(right<m.bound)
    length=np.linalg.norm(ref[right]-ref[left],axis=1)
    keep=support&(length<1.8)
    a,b,r=left[keep],right[keep],length[keep]
    p,q=left[~support],right[~support]
    def properties(s,t):
        h,u=((materials[s]+materials[t])*.5).T
        return h,u,abs(materials[s,0]-materials[t,0])
    h,u,dh=properties(a,b)
    key=19+35*h-7*dh
    c=(.038+.090*u)*(1-.4*dh)
    vis=.22+.44*u
    hc,uc,_=properties(p,q)
    contact=145+100*hc-20*abs(materials[p,0]-materials[q,0])
    damp=3.2+3*uc
    first=np.full(len(a),161.)
    time=161.
    force_total=0.
    values=[x.copy()]
    for step in range(steps):
        line=x[b]-x[a]
        ln=np.linalg.norm(line,axis=1)
        direction=line/ln[:,None]
        s=ln/r-1.
        if step==0:
            hist=[s.copy()]*4
        hist=hist[1:]+[s]
        dynamic=np.clip(s-np.mean(hist,axis=0),-.05,.05)
        elastic=key*(1.+.65*np.minimum(abs(s),.35)+.85*dynamic)
        opening=np.einsum("ij,ij->i",v[b]-v[a],direction)
        f=((first>step)*(s*elastic+vis*opening))[:,None]*direction
        force=np.zeros_like(x)
        np.add.at(force,a,f)
        np.add.at(force,b,-f)
        d=x[q]-x[p]
        dist=np.linalg.norm(d,axis=1)
        observed=dist<1.
        i,j=p[observed],q[observed]
        norm=d[observed]/dist[observed,None]
        closing=np.einsum("ij,ij->i",v[j]-v[i],norm)
        push=np.maximum(0.,contact[observed]*(1-dist[observed])-damp[observed]*closing)
        np.add.at(force,i,-push[:,None]*norm)
        np.add.at(force,j,push[:,None]*norm)
        if (push>0).any():
            time=min(time,float(step+1))
        force_total+=.01*push.sum()
        v+=.01*force/mass[:,None]
        x+=.01*v
        first[(first>step)&(s>c*(1+.70*dynamic))]=step+1
        if (step+1)%4==0:
            values.append(x.copy())
    return dict(x=np.array(values),v=v,first=first,hit=time,impulse=float(force_total))
