"""Disjoint 3-D families, unknown inputs for the reference and registered image acquisition."""
import numpy as np
import torch
from bodies10 import rotation
from families import heterogeneity,flexure,targets
from twins17 import novel
from grid19 import Brick,ArrayRig,probe
from rig13 import raster,ImageSet
from probe16 import expose,PULSE
from volume13 import DATES
from matter16 import lab
from actions19 import ACTIONS,action,mount

SPACE=2026192000
SHAPES=((6,5,5),(5,5,5),(7,5,5),(6,6,5),(8,5,5),(6,5,6),(8,6,5))
# This list fixes independent random namespaces. No label is passed to predictors.
DOMAINS=("fit","dev","cal","volume","vdev","vcal","main","wide","depth","shift","joint","blank",
         "quiet","noise","field","harsh","late","double","missing","demo","vdemo","probe")
SENSORS=("clean","noise","novel","both")


def geometry(code,device="cuda"):
    m=Brick(SHAPES[code],False,device)
    return m,ArrayRig(m),Brick(m.shape,True,device)


def design(part,group,j):
    if part=="A":
        code=0
        cond=SENSORS[j%4] if group in ("fit","dev","cal") else {
             "quiet":"clean","noise":"noise","field":"novel","harsh":"both","double":"noise",
             "late":"clean","missing":"both","demo":"clean"}[group]
    else:
        if group in ("fit","dev","cal","volume","vdev","vcal"):
            code=j%4
            cond=("clean","clean","noise","novel")[(j//4)%4]
        else:
            code={"main":0,"wide":4,"depth":5,"shift":0,"joint":6,"blank":0,"demo":0,"vdemo":4,"probe":0}[group]
            cond="both" if group in ("joint","shift") else "clean"
    return code,cond


def seedkey(part,group,j):
    return SPACE+{"A":0,"B":1,"V":2}[part]*10_000_000+DOMAINS.index(group)*100_000+j*128


def generate(m,part,group,j,n=32):
    """Twins with the same public geometry, outer materials, input action and optical errors."""
    key=seedkey(part,group,j)
    _,cond=design(part,group,j)
    stress=group in ("shift","joint","field","harsh","missing")
    wide_motion=group in ("shift","joint")
    x0=m.ref.cpu().numpy()
    core=m.core.cpu().numpy()
    co,a,b=(z.cpu().numpy() for z in (m.xyz,m.u,m.w))
    data=[]
    for i in range(n):
        rng=np.random.default_rng([key,i,12])
        which=int(rng.integers(3))
        labels=(x0[:m.bound,which]>rng.uniform(-.48,.48))
        if rng.uniform()<.5:
            labels=~labels
        cat=np.r_[labels.astype(np.int64),np.full(m.n-m.bound,rng.integers(2),np.int64)]
        cat[core]=-1
        mat=np.array([[rng.uniform(.055,.19),rng.uniform(.74,.95)],
                      [rng.uniform(.80,.95),rng.uniform(.28,.50)]],np.float32)
        x=x0.copy()
        x[m.bound:]+=np.array([(m.shape[0]-1)*.5+2.+rng.uniform(.32,.64),*rng.uniform(-.65,.65,2)])
        v=np.zeros_like(x)
        speed=rng.uniform(2.22,2.60) if wide_motion else rng.uniform(1.82,2.4)
        v[m.bound:]=np.array([-speed,*rng.uniform(-.31,.31,2)])
        r=rotation(rng.uniform(-.64,.64,3))
        for variant in range(2):
            draw=np.random.default_rng([key,i,variant,111])
            if cond in ("novel","both") and not stress:
                field,gap=novel(co,a,b,draw)
            else:
                field,gap=heterogeneity(co,a,b,draw,stress)
            data.append(dict(x=x@r.T,v=v@r.T,shell=cat,materials=mat,mass=np.full(m.n,1.18,np.float32),
                             field=field,gap=gap))
    d={k:torch.as_tensor(np.stack([row[k] for row in data]),device=m.device) for k in data[0]}
    p={k:d.pop(k) for k in ("x","v","shell","materials","mass")}
    assert all(torch.equal(z[::2],z[1::2]) for z in p.values())
    m.validate(p)
    d["prior"]=p
    return d


def probe_images(rig,d,part,group,j):
    _,cond=design(part,group,j)
    noise=cond in ("noise","both")
    seed=seedkey(part,group,j)+610000000
    output=[]
    for index,t in enumerate(PULSE):
        im=expose(rig,d["acquisition"][:,index].contiguous(),t,seed+index,noise)
        if group in ("blank","missing"):
            im=ImageSet(t,torch.zeros_like(im.rgb),torch.zeros_like(im.z))
        output.append(im)
    return output


def unseen(m,p,group,j):
    n=len(p["x"])//2
    shots=[]
    clocks=[]
    targets=m.ref[:m.bound].cpu().numpy()
    seed=seedkey("A",group,j)
    for i in range(n):
        gen=np.random.default_rng([seed,501,i])
        # Locations inside the acquisition gaps, not just packet dates.
        start=int(gen.integers(6,79))
        if group=="late":
            start=int(gen.integers(84,96))
        if group=="double":
            start=int(gen.integers(6,33))
        end=int(gen.integers(55,79)) if group=="double" else 200
        if group=="demo":
            start=50
        modes=[]
        for repeat in range(2):
            style=int(gen.integers(4))
            if group in ("harsh","field","missing"):
                style=4+int(gen.integers(2))
            a=np.zeros((m.n,3),np.float32)
            a[:m.bound]=flexure(targets,gen,style,False)
            modes.append(a)
        shots.append(np.stack(modes))
        clocks.append([start,end])
    local=torch.tensor(np.stack(shots),device=m.device).repeat_interleave(2,0)
    kicks=lab(local,m.axes(p))
    time=torch.tensor(clocks,dtype=torch.long,device=m.device).repeat_interleave(2,0)
    assert kicks[:,:,:m.bound].mean(2).abs().max()<2.e-6
    return time,kicks


def intervene(w,time,dv):
    # Unknown exogenous impact only on the independent physical reference.
    if w.net is not None or time!=w.step or time>=96:
        raise ValueError("Reference only")
    before=w.p(),w.l(),w.kin()
    w.v=w.v+dv
    w.paid_p+=w.p()-before[0]
    w.paid_l+=w.l()-before[1]
    w.net_kin+=w.kin()-before[2]


def fork_motion(m,d,group,j):
    p=d["prior"]
    t,delta=unseen(m,p,group,j)
    d["shock"]=t
    for case in ("still","kick"):
        w=m.world(p,None,d["field"],d["gap"])
        if case=="kick":
            for time in sorted(set(t[t<96].cpu().flatten().tolist())):
                w.advance(time)
                change=(delta*(t==time)[...,None,None]).sum(1)
                intervene(w,time,change)
        y=w.finish()
        d[case]=targets(y)
        assert not y["violations"].any() and (y["hit"]<=160).all()
    valid=(torch.arange(41,device=m.device)[None]*4<=t[:,:1])
    assert torch.equal(d["kick"]["x"][valid],d["still"]["x"][valid])


def frames(rig,d,group,j):
    seed=seedkey("A",group,j)+630000000
    _,cond=design("A",group,j)
    noise=cond in ("noise","both")
    out={}
    for case in ("still","kick"):
        packets=[]
        for i,t in enumerate(DATES):
            im=raster(rig,d[case]["x"][:,t//4],t,seed+i,noise,2)
            if group=="missing":
                im=ImageSet(t,torch.zeros_like(im.rgb),torch.zeros_like(im.z))
            packets.append(im)
        out[case]=packets
    return out


@torch.no_grad()
def family(m,part,group,j,n=32,forward=False,cut=None):
    d=generate(m,part,group,j,n)
    d["acquisition"],d["probe_residual"]=probe(m,d["prior"],truth=d)
    if part=="A":
        fork_motion(m,d,group,j)
    elif forward:
        assert cut is not None
        z=dict(material=d["field"],absent=d["gap"])
        for k in ACTIONS:
            g,p,local=mount(m,cut,d["prior"],z,k)
            y=action(g,p,local,None,k)
            assert not y["violations"].any()
            assert (y["hit"]<=160).all() if k in ("strike","side","notch") else not y["impulse"].any()
            d[k]=targets(y)
    return d
