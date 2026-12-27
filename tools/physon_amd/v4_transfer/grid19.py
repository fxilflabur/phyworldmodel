"""Public geometry and registered controls on a variable-size 3-D lattice."""
import torch
import numpy as np
from bodies10 import Mesh3,truth_table
from volume13 import Chamber,expand
from rig13 import Rig,AXES,PITCH,WIDTH
from matter16 import lab,specimen
from probe16 import PULSE,MAG


class Brick(Mesh3):
    """Only public shell nodes may be milled away. Hidden positions retain their integer IDs."""
    def __init__(self,shape=(6,5,5),cut=False,device="cpu"):
        self.device=torch.device(device)
        self.shape=tuple(shape)
        self.cut=cut
        if len(shape)!=3 or min(shape)<5 or max(shape)>9:
            raise ValueError("unsupported geometry")
        ids=np.indices(shape).reshape(3,-1).T
        internal=np.all((ids>0)&(ids<np.array(shape)-1),axis=1)
        # Open a transverse groove in the public upper surface, away from the axis anchors.
        remove=(ids[:,0]==shape[0]//2)&(ids[:,1]==shape[1]-1)
        keep=~remove if cut else np.ones(len(ids),bool)
        assert not (internal&~keep).any()
        p=ids-ids.mean(0)
        striker=np.indices((3,4,3)).reshape(3,-1).T
        q=striker-striker.mean(0)
        self.bound=int(keep.sum())
        self.n=self.bound+len(q)
        x=np.concatenate((p[keep],q)).astype(np.float32)
        a,b=np.triu_indices(self.n,1)
        same=(a<self.bound)==(b<self.bound)
        dist=np.linalg.norm(x[a]-x[b],axis=1)
        selected=same&(dist<1.8)
        t=lambda v:torch.as_tensor(v,device=self.device)
        self.ref=t(x)
        self.device=self.ref.device
        self.keep=t(np.r_[np.where(keep)[0],np.arange(len(q))+len(ids)]).long()
        self.right=t(np.arange(self.n)>=self.bound)
        self.a,self.b=t(a[selected]),t(b[selected])
        self.i,self.j=t(a[~same]),t(b[~same])
        self.rest=t(dist[selected])
        self.e,self.nc=len(self.a),len(self.i)
        self.count=t(np.bincount(np.r_[a[selected],b[selected]],minlength=self.n)).float()
        self.mask=t(np.r_[internal[keep],np.zeros(len(q),bool)]).bool()
        self.faces=torch.where(~self.mask&~self.right)[0]
        self.core=torch.where(self.mask)[0]
        self.edges=torch.where(self.mask[self.a]&self.mask[self.b])[0]
        self.xyz=self.ref[self.core]
        self.core_id=self.keep[self.core]
        inv=torch.full((self.n,),-1,device=device,dtype=torch.long)
        inv[self.core]=torch.arange(len(self.core),device=device)
        self.u,self.w=inv[self.a[self.edges]],inv[self.b[self.edges]]
        self.axis=t(np.array([shape[1]*shape[2],shape[2],1]))
        assert torch.equal(self.keep[self.axis],self.axis)
        self.node=ids[keep]
        assert len(self.core)==int(np.prod(np.asarray(shape)-2)) and self.count.min()>0
        self.exterior=torch.where(~self.mask&~(self.right&(self.ref.abs()<self.ref.new_tensor([.5,1.,.5])).all(1)))[0]
        if len(self.exterior)>255:
            raise ValueError("Renderer supports at most 255 exterior points")
        self.eta=t(np.asarray(shape,np.float32))
        self.index=t(np.arange(len(self.core)))

    def axes(self,p):
        return p["x"][:,self.axis]-p["x"][:,:1]

    def validate(self,p):
        if set(p)!={"x","v","mass","shell","materials"}:
            raise ValueError("Only the public state is allowed")
        b=len(p["x"])
        for k,shape in dict(x=(b,self.n,3),v=(b,self.n,3),mass=(b,self.n),shell=(b,self.n),materials=(b,2,2)).items():
            if p[k].shape!=shape or not torch.isfinite(p[k]).all() or p[k].device!=self.device:
                raise ValueError(k)
        if p["shell"].dtype!=torch.long or not (p["shell"][:,self.core]==-1).all():
            raise ValueError("Internal descriptor leak")
        if not ((p["shell"][:,~self.mask]==0)|(p["shell"][:,~self.mask]==1)).all() or not (p["mass"]==1.18).all():
            raise ValueError("Invalid exterior or mass")

    def transplant(self,source,p,estimate):
        if source.cut or not self.cut or source.shape!=self.shape:
            raise ValueError("Use an intact source and its milled counterpart")
        if not all(torch.equal(getattr(self,k),getattr(source,k)) for k in ("core_id","u","w")):
            raise ValueError("Unmatched hidden material coordinates")
        if not torch.equal(source.ref[self.keep],self.ref):
            raise ValueError("Unmatched reference positions")
        q={k:(v if k=="materials" else v[:,self.keep].contiguous()) for k,v in p.items()}
        self.validate(q)
        # Same ordered physical sites and edge endpoints. Reuse the exact same latent tensors.
        return q,estimate

    def world(self,p,net,mu,gaps):
        self.validate(p)
        b=len(p["x"])
        if mu.shape!=(b,len(self.core)) or gaps.shape!=(b,len(self.edges)) or gaps.dtype!=torch.bool:
            raise ValueError("Internal field dimensions")
        if not torch.isfinite(mu).all() or (mu<0).any() or (mu>1).any():
            raise ValueError("Internal mixture range")
        field=p["shell"].float().clone()
        field[:,self.core]=mu
        empty=torch.zeros((b,self.e),device=self.device,dtype=torch.bool)
        empty[:,self.edges]=gaps
        init={k:p[k] for k in ("x","v","materials","mass")}
        init.update(category=p["shell"].clamp_min(0),absent=empty)
        world=Chamber(self,init,net)
        table=truth_table(p["materials"]) if net is None else net.encode(p["materials"])
        left,right=field[:,self.a],field[:,self.b]
        lo,hi=torch.minimum(left,right),torch.maximum(left,right)
        world.mat=torch.bmm(torch.stack((1.-hi,hi-lo,lo),-1),table)
        return world


class ArrayRig(Rig):
    def __init__(self,m):
        self.device=m.device
        self.mesh=m
        unit=lambda v:v/v.norm(dim=-1,keepdim=True)
        n=unit(m.ref.new_tensor(AXES))
        u=unit(torch.linalg.cross(m.ref.new_tensor([0.,1.,0.]).expand_as(n),n))
        self.axes=torch.stack((u,torch.linalg.cross(n,u),n),1)
        self.origin=m.ref.new_tensor([1.8,0.,0.])
        self.surface=m.exterior
        self.flag=m.right[self.surface]
        self.bodies=torch.stack((~self.flag,self.flag)).float()
        self.offset,self.query=self.pix(6),self.pix(5)
        self.range=torch.arange(WIDTH,device=m.device)
        self.count=len(self.surface)
        self.ids=torch.arange(self.count,device=m.device,dtype=torch.int32)
        self.pitch=m.ref.new_tensor([PITCH,PITCH,1.])


def probe(m,p,net=None,truth=None):
    """One reset for each load. No impact trajectory is an input."""
    if (net is None)!=(truth is not None) or m.cut:
        raise ValueError("Probe input is neither a reference nor a legal baseline")
    b=len(p["x"])
    expanded=expand(p,3)
    speed=m.ref.new_zeros(3,m.n,3)
    for j in range(3):
        q=m.ref[:m.bound]
        mask=q[:,j].abs()==q[:,j].abs().max()
        speed[j,:m.bound,j]=-q[:,j].sign()*mask*MAG
        speed[j,:m.bound,(j+1)%3]=speed[j,:m.bound,j]*q[:,(j+2)%3]*.29
    expanded["v"]=lab(speed.repeat(b,1,1),m.axes(expanded))
    f=m.ref.new_full((3*b,len(m.core)),.5) if net is not None else truth["field"].repeat_interleave(3,0)
    missing=torch.zeros((3*b,len(m.edges)),device=m.device,dtype=torch.bool) if net is not None else truth["gap"].repeat_interleave(3,0)
    w=m.world(expanded,net,f,missing)
    w.advance(96)
    if w.fault.any() or w.impulse.any() or w.res.max()>2.e-5 or ((w.first>0)&(w.first<=96)).any():
        raise RuntimeError("Probe did not preserve the original structure")
    return torch.stack([w.frames[k][0] for k in PULSE],1),w.res


def observe(m,rig,p,net,pictures,matched=False):
    if net is None or tuple(k.step for k in pictures)!=PULSE:
        raise ValueError("Expected four successive registered probe frames")
    b=len(p["x"])
    if matched:
        if b%2 or any(not torch.equal(a[::2],a[1::2]) for a in p.values()):
            raise ValueError("Different public states cannot share the nominal path")
        base={k:v[::2].contiguous() for k,v in p.items()}
    else:
        base=p
    nominal,_=probe(m,base,net)
    if matched:
        nominal=nominal.reshape(-1,3,4,m.n,3).repeat_interleave(2,0).flatten(0,1)
    tape=[]
    n=len(m.faces)
    for j,frame in enumerate(pictures):
        frame.check(3*b,m.device)
        dy,q=sample(rig,nominal[:,j].contiguous(),frame,n)
        uv=specimen(dy.reshape(b,3,n,3),m.axes(p))
        tape.append(torch.cat((uv,q.reshape(b,3,n,1)),3))
    return torch.stack(tape,2).permute(0,3,1,2,4).contiguous()


def sample(rig,nominal,im,n):
    from rig13 import raster
    # No ground-truth windows or renderer IDs. Differences remove deterministic window bias.
    ideal=raster(rig,nominal,im.step)
    vec,weight,flux,_=rig.read(nominal,im)
    ref,base,reference,_=rig.read(nominal,ideal)
    delta=vec-ref
    valid=(weight>0)&(base>0)&((flux-reference).abs()<.55)&(delta.norm(dim=-1)<.04)
    conf=(base*weight*valid).clamp(0.,1.)
    fused=(delta*conf[...,None]).sum(1)/conf.sum(1).clamp_min(.2)[...,None]
    return fused[:,:n],(conf[:,:,:n].sum(1)/3.)
