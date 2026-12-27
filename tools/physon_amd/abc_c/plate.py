"""Independent dimensionless notched lattice. Histories are imposed; the probe has a free interior."""
import math
import torch
import numpy as np
from trial import rng

H=32
DEFAULT=256
DURATION=10.24
TAGS=("hold","one","three","six","west","east")
LAWS=("elastic","soft","fatigue","both")
TOL=32*torch.finfo(torch.float32).eps


class Plate:
    def __init__(self,device="cuda"):
        self.device=device
        grid=np.array([(x,y) for x in range(8) for y in range(8)],dtype=np.float32)
        idx=np.arange(64).reshape(2,4,2,4).transpose(0,2,1,3).reshape(4,16)
        dist=np.linalg.norm(grid[:,None]-grid[None,:],axis=-1)
        a,b=np.where(np.triu((dist>0)&(dist<1.5),1))
        def ts(x):return torch.as_tensor(x,device=device)
        self.ref=ts(grid-3.5)
        self.s,self.d=ts(a),ts(b)
        self.n,self.e=64,len(a)
        self.rest=ts(dist[a,b])
        self.u0=(self.ref[self.d]-self.ref[self.s])/self.rest[:,None]
        self.block=ts(idx)
        self.reorder=self.block.flatten().argsort()
        conn=[[] for _ in range(64)]
        for i,(x,y) in enumerate(zip(a,b)):
            conn[x].append(i);conn[y].append(i)
        inf=ts(np.array([row+[self.e]*(8-len(row)) for row in conn]))
        self.safe_inc=inf.clamp_max(self.e-1)
        self.slot_ok=inf<self.e
        ids=ts(np.arange(64))[:,None]
        self.neighbors4=torch.where(self.slot_ok,self.s[self.safe_inc]+self.d[self.safe_inc]-ids,ids)
        self.anchors=(self.ref[:,1].abs()==3.5)[None,:,None]
        self.axis=torch.stack((self.ref[:,0]*0,self.ref[:,1]),1)
        self.top=self.ref[:,1]==3.5
        self.conn=ts(np.eye(64,dtype=np.float32)[a]-np.eye(64,dtype=np.float32)[b])
        self.mids=(self.ref[self.s]+self.ref[self.d])*.5
        self.eye=torch.eye(64,device=device)
        self.blocks=ts(idx[:, :,None]*64+idx[:,None,:])

    def geometry(self,x):
        d=x[:,self.d]-x[:,self.s]
        length=d.norm(dim=-1).clamp_min(1e-7)
        return (length-self.rest)/self.rest,d/length[...,None]

    def graph(self,live):
        # Fixed during the observation window, restricted to surviving intra-cell paths.
        x=self.eye.expand(len(live),-1,-1).clone()
        x[:,self.s,self.d]=live.float()
        x[:,self.d,self.s]=live.float()
        g=x.flatten(1)[:,self.blocks].reshape(-1,16,16)
        for _ in range(4):g=torch.bmm(g,g).clamp_max(1.)
        rep=g.argmax(-1).view(-1,4,16)
        return self.block[None].expand(len(x),-1,-1).gather(-1,rep).flatten(1)[:,self.reorder]

    def scatter(self,pair):
        return self.conn.T@pair


def source(m,split,start,n):
    """One material and notch per source. Repeated trials share the same plate."""
    rows=[];fluct=[];programs=[]
    unseen=split in ("test","low","sweep")
    for i in range(start,start+n):
        g=rng(split,i)
        peak=g.uniform(.040,.047)
        probe=g.uniform(.007,.012) if split=="low" else g.uniform(.041,.085)
        side=g.choice([-1,1])
        cut=g.integers(1,4) if not unseen else g.integers(2,5)
        y=g.choice([-1.,1.]) if not unseen else g.choice([-2.,0.,2.])
        K=g.uniform(3.85,4.15) if not unseen else g.choice([3.72,4.28])
        c=g.uniform(.078,.082) if not unseen else g.choice([.077,.083])
        rows.append((peak,probe,side,cut,y,K,c))
        fluct.append(g.uniform(-1.,1.,(2,m.e)))
        # Six slots of five samples, followed by two identical rest measurements.
        # Each trial has equal duration and at least one common spatially uniform peak.
        order=g.permutation(6)
        weights=np.zeros((6,H,2),np.float32)
        for j in range(6):
            for slot in range(6):
                if j==0:continue
                if slot not in order[:(1 if j==1 else 3 if j==2 else 6)]:continue
                v=([.2,.65,1.,.4,0.] if g.random()<.5 else [.5,1.,.65,.2,0.]) if unseen else [.5,1.,.5,0.,0.]
                if j>=4:v=[.2,.65,1.,.4,0.] if unseen else [.5,1.,.5,0.,0.]
                weights[j,slot*5:slot*5+5,0]=v
                if j>=4 and slot!=order[0]:
                    weights[j,slot*5:slot*5+5,1]=np.asarray(v)*(-1 if j==4 else 1)
        weights[0,:28,0]=1.
        weights[0,:2,0]=[.5,1.]
        weights[0,28,0]=.5
        programs.append(weights)
    def ts(a):return torch.as_tensor(np.array(a,dtype=np.float32),device=m.device)
    peak,probe,side,cut,y,K,c=ts(rows).T
    d=ts(fluct)
    k0=K[:,None]*(1.+.045*d[:,0])
    crit=c[:,None]*(1.+.035*d[:,1])
    notch=(side[:,None]*m.mids[:,0]>3.5-cut[:,None])&((m.mids[:,1]-y[:,None]).abs()<.1)
    assert notch.any(1).all()
    return dict(live=~notch,k=k0,crit=crit,peak=peak,probe=probe,program=ts(programs))


def preload(m,s,law,history,chosen=None):
    """Only the reference retains q. The student receives strain, public commands and topology."""
    ids=torch.arange(len(s["peak"]),device=m.device) if chosen is None else chosen
    p=s["program"][ids,history]
    length=len(ids)
    live=s["live"][ids]
    amp=s["peak"][ids,None,None]
    f=m.ref[:,0]/7
    factor=p[:,:,0,None]-.43*p[:,:,1,None].abs()+.82*p[:,:,1,None]*f
    x=m.ref[None,None]+(amp*factor)[...,None]*m.axis
    stretch=m.geometry(x.flatten(0,1))[0].view(length,H,-1)
    r=stretch.clamp_min(0.)
    increments=torch.diff(r.pow(3),dim=1,prepend=torch.zeros_like(r[:,:1])).clamp_min(0.)/(3*.05**2)
    q=increments.sum(1)*live
    k,c=s["k"][ids],s["crit"][ids]
    mode=torch.as_tensor(law,device=m.device).expand(length)
    soft=(mode%2==1)[:,None]
    fatigue=(mode>=2)[:,None]
    # Sufficient condition: even the largest extension is below the smallest threshold.
    margin=torch.where(live,c*(1.-3.*q*fatigue).clamp_min(.5)-r.amax(1),1.).amin(1)
    assert (margin>0).all(),float(margin.min())
    assert (x[:,-2:]==m.ref).all()
    mask=live[:,None]
    view=dict(live=live,soft=soft,fatigue=fatigue,r=stretch*mask,
              control=p[:,:,0]*amp[:,:,0],probe=s["probe"][ids])
    # The local kinematic warp is a fixture response, not a second actor command.
    truth=dict(k=k,crit=c,q=q,margin=margin)
    return view,truth


def probe(m,view,params,steps=DEFAULT):
    """A symmetric displacement-controlled tensile probe. Integrate until fixed censor time."""
    dt=DURATION/steps
    n=len(view["live"])
    x=m.ref[None].expand(n,-1,-1)
    v=torch.zeros_like(x)
    live=view["live"]
    q=params["q"]
    soft,fatigue=view["soft"],view["fatigue"]
    first=torch.where(live,steps+1,0).int()
    old=torch.zeros_like(q)
    force_curve=[];pos=[];vel=[];curve=[]
    phase=torch.arange(0,steps+1,device=m.device).float()/steps
    strain=view["probe"][:,None]*(.5-.5*torch.cos(math.pi*phase[None]))
    faults=torch.zeros(3,device=m.device,dtype=torch.int64)
    res=x.new_zeros(3)
    orig=live
    for j in range(steps):
        st,u=m.geometry(x)
        now=st.clamp_min(0.)
        fresh=q+(now.pow(3)-old.pow(3)).clamp_min(0.)/(3*.05**2)*live
        k=params["k"]*(1.-2.*fresh*soft).clamp_min(.5)
        limit=params["crit"]*(1.-3.*fresh*fatigue).clamp_min(.5)
        pair=(k*st*live)[...,None]*u
        inner=m.scatter(pair)
        force_curve.append(-inner[:,m.top,1].sum(1))
        free=(v+dt*inner)*(1.-.32*dt)
        bound=m.ref+strain[:,j+1,None,None]*m.axis
        vn=torch.where(m.anchors,(bound-x)/dt,free)
        constraint=(vn-free)*m.anchors
        residual=(vn-v+(.32*dt)*(v+dt*inner)-constraint).sum(1).norm(dim=1)
        norm=inner.norm(dim=-1).sum(1)
        net=inner.sum(1).norm(dim=1)/norm.clamp_min(1e-10)
        tau=(x[...,0]*inner[...,1]-x[...,1]*inner[...,0]).sum(1).abs()
        torque=tau/(x.norm(dim=-1)*inner.norm(dim=-1)).sum(1).clamp_min(1e-10)
        momentum=residual/(v.norm(dim=-1).sum(1)+vn.norm(dim=-1).sum(1)+dt*norm).clamp_min(1e-10)
        res=torch.maximum(res,torch.stack((net,torque,momentum)).amax(1))
        gone=live&(st>limit)
        first=torch.where(gone,j+1,first)
        faults[0]+=((~live)&pair.ne(0).any(-1)).sum()
        faults[1]+=(fresh<q).sum()
        live=live&~gone
        faults[2]+=(live!=(first>j+1)).sum()
        q,old=fresh,now
        x=torch.where(m.anchors,bound,x+dt*vn)
        v=vn
        if (j+1)%(steps//16)==0:
            pos.append(x);vel.append(v);curve.append((orig&~live).sum(1))
    first_event=torch.where(orig,first,steps+1).amin(1)
    idx=torch.as_tensor([steps//8,steps//4],device=m.device)
    force=torch.stack(force_curve,1)
    slope=(force[:,idx[1]]-force[:,idx[0]])/(strain[:,idx[1]]-strain[:,idx[0]]).clamp_min(1e-7)
    xy=torch.stack(pos,1)
    assert torch.isfinite(xy).all() and torch.isfinite(force).all() and not faults.any()
    assert float(res.max())<=TOL,res.tolist()
    return dict(first=first,hit=first_event,alive=live,count=torch.stack(curve,1),force=force,
                x=xy,v=torch.stack(vel,1),slope=slope,residual=res,violations=faults)


def expand(m,s):
    n=len(s["live"])
    idx=torch.arange(24*n,device=m.device)
    ids=idx//24
    view,truth=preload(m,s,(idx//6)%4,idx%6,ids)
    return view,truth
