"""Independent 3-D specimen generator and reference dynamics. Only this side has access to the realization."""
import torch,numpy as np
from trial import rng,PREFIX,SPLIT
from world import LEVELS,PULSE,strength,energy,act


def specimens(m,split,offset,n,kind=None):
    from bodies10 import rotation
    coords=m.ref.cpu().numpy()
    core=m.core.cpu().numpy()
    loc=m.xyz.cpu().numpy()/(.5*(np.array(m.shape)-1.))
    u,v=m.u.cpu().numpy(),m.w.cpu().numpy()
    stress=split in ("noise","both","jointdev","deform")
    rows=[]
    for i in range(offset,offset+n):
        gen=rng(split,i)
        axis=gen.integers(0,3)
        skin=(coords[:,axis]>gen.uniform(-.48,.48)).astype(np.int64)
        if gen.random()<.5:skin=1-skin
        skin[m.bound:]=gen.integers(2);skin[core]=-1
        mat=np.array([[gen.uniform(.055,.19),gen.uniform(.74,.95)],
                      [gen.uniform(.80,.95),gen.uniform(.28,.50)]],np.float32)
        x=coords.copy();x[m.bound:]+=np.array([.5*(m.shape[0]-1)+2.+gen.uniform(.30,.56),*gen.uniform(-.48,.48,2)])
        vel=np.zeros_like(x);vel[m.bound:]=np.array([-gen.uniform(1.92,2.40),*gen.uniform(-.28,.28,2)])
        rot=rotation(gen.uniform(-.58,.58,3))
        # Include both informative loading and a subcritical, ambiguous region.
        height=gen.uniform(.68,1.00) if i%4 else gen.uniform(.33,.62)
        category=int(gen.integers(2))
        for twin in (0,1):
            g=np.random.default_rng([PREFIX+SPLIT[split]+i,0 if split in ("twins","paired") else twin,379])
            d=g.normal(size=3);d/=np.linalg.norm(d)
            phi=loc@d+g.uniform(-.18,.18)
            if stress:phi+=.33*np.sin(6.*loc[:,1]+3.*loc[:,2]+g.uniform(-2.,2.))
            f=.07+.86/(1.+np.exp(-phi*(12. if not stress else 18.)))
            cracks=(phi[u]*phi[v]<=0.)
            miss=np.where(cracks,.43 if not stress else .73,.026 if not stress else .050)
            holes=g.random(len(u))<miss
            level=(twin^category) if split in ("twins","paired") else int(g.integers(2))
            rows.append(dict(x=x@rot.T,v=vel@rot.T,shell=skin,mass=np.full(m.n,1.18,np.float32),
                         materials=mat,field=f.astype(np.float32),gap=holes,level=level,height=height))
    tensors={k:torch.as_tensor(np.stack([r[k] for r in rows]),device=m.device) for k in rows[0]}
    p={k:tensors.pop(k).contiguous() for k in ("x","v","shell","mass","materials")}
    m.validate(p)
    assert all(torch.equal(x[::2],x[1::2]) for x in p.values())
    tensors["height"]=tensors["height"].float()
    return p,tensors


def field(d):
    return dict(material=d["field"],absent=d["gap"])


def regime(d):
    return d["field"].new_tensor(LEVELS)[d["level"]]


def survey(m,rig,p,d,split,offset):
    from volume13 import expand
    from matter16 import lab
    from probe16 import MAG,expose
    from rig13 import ImageSet
    # Use the true critical regime during the nondestructive observation as well.
    b=len(p["x"]);a=expand(p,3)
    v=m.ref.new_zeros(3,m.n,3)
    for j in range(3):
        q=m.ref[:m.bound]
        end=q[:,j].abs()==q[:,j].abs().max()
        v[j,:m.bound,j]=-q[:,j].sign()*end*MAG
        v[j,:m.bound,(j+1)%3]=v[j,:m.bound,j]*q[:,(j+2)%3]*.29
    a["v"]=lab(v.repeat(b,1,1),m.axes(a))
    w=m.world(a,None,d["field"].repeat_interleave(3,0),d["gap"].repeat_interleave(3,0))
    strength(m,w,regime(d).repeat_interleave(3))
    w.advance(96)
    energy(m,w)
    assert not w.impulse.any() and not ((w.first>0)&(w.first<=96)).any()
    packets=[]
    seed=PREFIX+SPLIT[split]+offset+902110001
    for i,t in enumerate(PULSE):
        im=expose(rig,w.frames[t][0].contiguous(),t,seed+173*i,split in ("noise","both","jointdev"))
        if split=="blank":im=ImageSet(t,torch.zeros_like(im.rgb),torch.zeros_like(im.z))
        packets.append(im)
    return packets
