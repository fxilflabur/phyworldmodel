"""Private C3 numerical apparatus. A controller gets geometry and requested readings only.
The entire plate is gripped during low-strain sensing, then only top and bottom for execution.
"""
import math
import numpy as np
import torch
from trial import rng
from plate import Plate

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

PAIRS=tuple((i,j) for i in range(6) for j in range(6) if i!=j)
PATHS=((-1,-1),)+tuple((i,-1) for i in range(6))+PAIRS
LEVELS=(.026,.041,.058,.076)
COMMANDS=tuple((i,a) for i in range(4) for a in LEVELS)
WAVE=(.26,.52,.77,1.,.72,.38,0.)
STEPS=160
AMP=.016


class Rig(Plate):
    def __init__(self,width):
        super().__init__(width)
        col=self.ref[:,0]+(width-1)/2
        self.zone=(col*4/width).long()
        self.ez=((self.mids[:,0]+width/2)*4/width).long().clamp(0,3)
        self.eb=torch.nn.functional.one_hot(self.ez,4).float()
        self.nb=torch.nn.functional.one_hot(self.zone,4).float()
        self.tz=self.top[:,None].float()*self.nb/(width/4)
        self.sz=(~self.anchors.flatten())[:,None].float()*self.nb/(6*width/4)
        # The same total imposed displacement and travel for every probe, including the blends.
        a=.12+.88*self.nb.T
        b=torch.cat([a,(a[0:1]+a[1:2])*.5,(a[2:3]+a[3:4])*.5])
        self.grip=b[...,None]*self.axis
        self.control=a[...,None]*self.axis
        self.level=torch.tensor([v for i,v in COMMANDS],device=self.device)
        self.reg=torch.tensor([i for i,v in COMMANDS],device=self.device)
        self.paths=torch.tensor(PATHS,device=self.device)
        self.phase=(1-torch.cos(math.pi*torch.arange(STEPS+1,device=self.device)/STEPS))*.5


def specimens(m,split,start,n,twin=False):
    transfer=split in ("place","both","widebench")
    assert (m.width==12)==transfer
    records=[];patches=[];noise=[];jitter=[]
    for i in range(start,start+n):
        g=rng(split,i)
        law=(4+i%4) if split in ("width","both","widebench") else i%4
        gap=g.choice([-2.,0.,2.]) if transfer else g.choice([-1.,1.])
        notch=int(g.integers(3,6) if transfer else g.integers(1,4))
        side=g.choice([-1.,1.])
        # Partially shared panel stiffness plus local variation. Hidden thresholds vary independently too.
        family=g.choice(3)
        local=g.uniform(-1,1,4)
        if family==1:local[[1,3]]=local[[0,2]]
        if family==2:local[[2,3]]=local[[0,1]]
        delta=.76*local+.24*g.uniform(-1,1)
        k=4.*(1.+.42*delta)
        c=.08*(1.+.15*delta+.13*g.uniform(-1,1,4))
        if split=="twins":c[:]=(.096 if twin else .060)
        patches.append([k,c])
        records.append([law,gap,notch,side,g.uniform(.72,1.34)])
        noise.append(g.normal(0.,.011 if split=="low" else .0027,(2,6,len(WAVE))))
        jitter.append(g.uniform(-1,1,(2,m.e)))
    ts=lambda a:torch.as_tensor(np.asarray(a,dtype=np.float32),device=m.device)
    law,gap,notch,side,rate=ts(records).T
    jitter=ts(jitter);fields=ts(patches)[:,:,m.ez]
    broken=(side[:,None]*m.mids[:,0]>(m.width-1)/2-notch[:,None])&((m.mids[:,1]-gap[:,None]).abs()<.10)
    assert broken.any(1).all()
    pr=dict(law=law.long(),k=fields[:,0]*(1.+.035*jitter[:,0]),crit=fields[:,1]*(1.+.022*jitter[:,1]),
            rate=rate[:,None],live=~broken,noise=ts(noise))
    geometry=torch.stack((gap/2,notch/(m.width/2),side,torch.full_like(gap,m.width/8)),1)
    return pr,geometry


def pick(pr,ids):
    return {k:v[ids] for k,v in pr.items()}


def initial(pr):
    q=torch.zeros_like(pr["k"])
    return q,pr["live"],q.new_zeros(len(q))


def measure(m,pr,state,choice,slot):
    q,live,work=state
    previous=torch.zeros_like(q)
    shape=m.grip[choice]
    readings=[];last=0.;last_reaction=0.
    for u in WAVE:
        x=m.ref+(u*AMP)*shape
        st,unit=m.geometry(x)
        q=torch.where(live,step(pr,q,previous,st,.32),q)
        k,limit=properties(pr,q)
        inner=m.scatter((k*st*live)[...,None]*unit)
        reaction=-(inner*shape).sum((1,2))
        work=work+(.5*(last_reaction+reaction)*((u-last)*AMP)).clamp_min(0.)
        live=live&(st<=limit)
        readings.append(reaction/m.width)
        previous=st;last=u;last_reaction=reaction
    assert last==0.
    sensor=torch.stack(readings,1)+pr["noise"][torch.arange(len(q),device=m.device),slot,choice]
    return (q,live,work),sensor


def labels(m,pr,state):
    q,live,work=state
    k,c=properties(pr,q)
    def region(x):return ((x*live)@m.eb)/(live.float()@m.eb).clamp_min(1)
    params=torch.stack((region(k)/4.,region(c)/.08),-1)
    wear=((1.-torch.exp(-q))*pr["live"]).sum(1)/pr["live"].sum(1)
    expense=torch.stack((work/m.width,wear,(pr["live"]&~live).sum(1).float()),1)
    return params,expense


def execute(m,pr,state,action,steps=STEPS,audit=False):
    q,live,_=state
    orig=live
    dt=10.24/steps
    x=m.ref[None].expand(len(q),-1,-1)
    v=torch.zeros_like(x)
    old=torch.zeros_like(q)
    shape=m.control[m.reg[action]]*m.level[action,None,None]
    phase=m.phase if steps==STEPS else (1.-torch.cos(math.pi*torch.arange(steps+1,device=m.device)/steps))*.5
    result=[];reaction=0.
    flags=torch.zeros(4,device=m.device)
    for i in range(steps):
        st,unit=m.geometry(x)
        nxt=torch.where(live,step(pr,q,old,st,dt),q)
        k,limit=properties(pr,nxt)
        force=(k*st*live)[...,None]*unit
        inner=m.scatter(force)
        reaction=reaction-(inner[:,:,1]@m.tz)
        if (i+1)%(steps//2)==0:
            result.append(reaction*(2./steps));reaction=0.
        vn=(v+dt*inner)*(1.-.32*dt)
        bound=m.ref+phase[i+1]*shape
        v=torch.where(m.anchors,(bound-x)/dt,vn)
        x=torch.where(m.anchors,bound,x+dt*v)
        active=live&(st<=limit)
        if audit:
            flags=torch.maximum(flags,torch.stack(((force*~live[...,None]).abs().amax(),
                (q-nxt).clamp_min(0.).amax(),(active&~live).float().amax(),
                (inner.sum(1).norm(dim=1)/inner.norm(dim=-1).sum(1).clamp_min(1e-10)).amax())))
        old,q,live=st,nxt,active
    result.extend([(orig&~live).float()@m.eb,(x-m.ref)[:,:,1].abs()@m.sz])
    y=torch.stack(result,-1)
    if audit:
        assert flags.max()<4e-6,flags
        return y,flags
    return y


def all_paths(m,pr):
    n=len(pr["live"]);ids=torch.arange(n,device=m.device)
    z=initial(pr)
    f=ids.repeat_interleave(6)
    c=torch.arange(6,device=m.device).repeat(n)
    s1,h1=measure(m,pick(pr,f),tuple(t[f] for t in z),c,0)
    c1,c2=m.paths[7:].T
    take=(ids[:,None]*6+c1).flatten()
    s2,h2=measure(m,pick(pr,ids.repeat_interleave(30)),tuple(t[take] for t in s1),c2.repeat(n),1)
    h0=h1.new_zeros(n,1,len(WAVE))
    one=h1.view(n,6,-1)
    first=torch.cat([h0,one,one[:,c1]],1)
    second=torch.cat([h0.expand(n,7,-1),h2.view(n,30,-1)],1)
    st=tuple(torch.cat([a[:,None],b.reshape(n,6,*a.shape[1:]),d.reshape(n,30,*a.shape[1:])],1).flatten(0,1)
             for a,b,d in zip(z,s1,s2))
    return st,torch.stack([first,second],2)


@torch.no_grad()
def bank(m,pr,geo):
    n=len(geo)
    ids=torch.arange(n,device=m.device)
    st,h=all_paths(m,pr)
    params,cost=labels(m,pick(pr,ids.repeat_interleave(37)),st)
    indices=ids.repeat_interleave(37*16)
    side=torch.arange(16,device=m.device).repeat(37*n)
    out=execute(m,pick(pr,indices),tuple(t.repeat_interleave(16,0) for t in st),side)
    return dict(geo=geo,read=h,param=params.view(n,37,4,2),cost=cost.view(n,37,3),out=out.view(n,37,16,4,4))
