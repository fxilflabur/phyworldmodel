"""Three calibrated cameras. Observation packets contain pixels and time only."""
from dataclasses import dataclass
import torch
from volume13 import DATES,masks

WIDTH=192
PITCH=11.
CENTER=(WIDTH-1)*.5
DEPTH=2048.
AXES=((.20,.92,.33),(-.42,-.22,.89),(.78,-.57,-.31))


@dataclass(frozen=True)
class ImageSet:
    step:int
    rgb:torch.Tensor
    z:torch.Tensor

    def check(self,b,device):
        if self.step not in DATES or self.rgb.dtype!=torch.uint8 or self.z.dtype not in (torch.uint16,torch.int32):
            raise ValueError("Bad sensor packet")
        if self.rgb.shape!=(b,3,WIDTH,WIDTH,3) or self.z.shape!=(b,3,WIDTH,WIDTH):
            raise ValueError("Cameras must be calibrated and registered")
        if self.rgb.device!=device or self.z.device!=device:
            raise ValueError("Wrong image device")

    def select(self,mode):
        if mode=="rgb":
            return ImageSet(self.step,self.rgb,torch.zeros_like(self.z))
        if mode in ("single","second","third"):
            i=("single","second","third").index(mode)
            rgb=torch.zeros_like(self.rgb)
            depth=torch.zeros_like(self.z)
            rgb[:,i]=self.rgb[:,i]
            depth[:,i]=self.z[:,i]
            return ImageSet(self.step,rgb,depth)
        return self


class Rig:
    """Public calibration. Camera bases map world displacements to u, v and optical range."""
    def __init__(self,m):
        self.device=m.ref.device
        self.mesh=m
        unit=lambda a:a/a.norm(dim=-1,keepdim=True)
        axis=unit(m.ref.new_tensor(AXES))
        up=m.ref.new_tensor([0.,1.,0.]).expand_as(axis)
        first=unit(torch.linalg.cross(up,axis))
        second=torch.linalg.cross(axis,first)
        self.axes=torch.stack((first,second,axis),1)
        self.origin=m.ref.new_tensor([1.8,0.,0.])
        self.surface=torch.nonzero(masks(m)[1]).flatten()
        self.flag=m.right[self.surface]
        self.bodies=torch.stack((~self.flag,self.flag)).float()
        self.offset=self.pix(6)
        self.query=self.pix(5)
        self.range=torch.arange(WIDTH,device=m.device)
        self.count=int(self.surface.numel())
        assert self.count==148
        self.ids=torch.arange(self.count,device=m.device,dtype=torch.int32)
        self.pitch=m.ref.new_tensor([PITCH,PITCH,1.])

    def pix(self,r):
        a=torch.arange(-r,r+1,device=self.device,dtype=torch.int32)
        v,u=torch.meshgrid(a,a,indexing="ij")
        return torch.stack((u.flatten(),v.flatten()),-1)

    def project(self,x):
        a=x[:,self.surface]-self.origin
        z=torch.einsum("bnj,vij->bvni",a,self.axes)
        return z[...,:2]*PITCH+CENTER,z[...,2]+12.

    def read(self,x,packet,rgb_only=False,repeat=1):
        """A fixed 11x11 pixel stencil around the *predicted* positions; no renderer side channel."""
        b=len(x)
        if b%repeat:
            raise ValueError("Incompatible hypothesis count")
        packet.check(b//repeat,self.device)
        uv,z=self.project(x)
        delta=self.query
        ij=uv.round().int()[...,None,:]+delta
        u,v=ij.unbind(-1)
        ok=(u>=0)&(v>=0)&(u<WIDTH)&(v<WIDTH)
        index=(v.clamp(0,WIDTH-1)*WIDTH+u.clamp(0,WIDTH-1)).long()
        batch=torch.arange(b,device=self.device)[:,None,None,None]//repeat
        view=torch.arange(3,device=self.device)[None,:,None,None]
        color=packet.rgb.reshape(-1,3,WIDTH*WIDTH,3)[batch,view,index]
        depth=packet.z.int().reshape(-1,3,WIDTH*WIDTH)[batch,view,index]
        signal=torch.where(self.flag[None,None,:,None],color[...,0],color[...,1]).float()
        other=torch.where(self.flag[None,None,:,None],color[...,1],color[...,0]).float()
        dz=depth.float()/DEPTH-z[...,None]
        available=ok&(signal>other+9.)
        if not rgb_only:
            available=available&(depth>0)&(dz.abs()<.365)
        weights=((signal-12.)/218.).clamp(0.,1.12)*available
        total=weights.sum(-1)
        unit=weights/total[...,None].clamp_min(.1)
        peak=weights.amax(-1)
        center=(unit@delta.float())+(uv.round()-uv)
        seen=(total>4.25)&(peak>.52)&(center.abs().amax(-1)<3.9)
        dist=(unit*dz).sum(-1) if not rgb_only else torch.zeros_like(total)
        quality=((total-3.)/4.0).clamp(.05,1.)*seen
        # Express camera-frame residuals in world coordinates.
        ray=torch.cat((center/PITCH,dist[...,None]),-1)
        vec=torch.einsum("bvnj,vjk->bvnk",ray,self.axes)
        return vec,quality,total,peak


def raster(rig,x,step,seed=None,stress=False,copies=1):
    """Flat spherical marker projections with an opaque depth buffer; internal particles never render."""
    uv,z=rig.project(x)
    b=len(x)
    if b%copies or step not in DATES:
        raise ValueError("Invalid synthetic exposure")
    n=rig.count
    device=x.device
    rng=None if seed is None else torch.Generator(device=device).manual_seed(seed)
    def draw(*shape,normal=False):
        fn=torch.randn if normal else torch.rand
        return fn((b//copies,3,*shape),device=device,generator=rng).repeat_interleave(copies,0)
    if rng is not None:
        # Camera-specific small correlated calibration error plus independent per-dot noise.
        uv=uv+draw(1,2,normal=True)*(.14 if stress else .065)+draw(n,2,normal=True)*(.15 if stress else .065)
        z=z+draw(1,normal=True)*(.018 if stress else .009)+draw(n,normal=True)*(.022 if stress else .009)
    ij=uv.round().int()[...,None,:]+rig.offset
    u,v=ij.unbind(-1)
    valid=(u>=0)&(u<WIDTH)&(v>=0)&(v<WIDTH)
    d2=(ij-uv[...,None,:]).square().sum(-1)
    back=2_000_000_000
    raw=(z*DEPTH).round().int().clamp(1,65535)
    candidate=raw*256+rig.ids
    values=torch.where(valid&(d2<=(.49*PITCH)**2),candidate[...,None],back)
    loc=(v.clamp(0,WIDTH-1)*WIDTH+u.clamp(0,WIDTH-1)).long().flatten(2)
    buf=torch.full((b,3,WIDTH*WIDTH),back,device=device,dtype=torch.int32)
    buf.scatter_reduce_(2,loc,values.flatten(2),reduce="amin",include_self=True)
    occupied=buf!=back
    idx=(buf%256).long()
    idx=idx.clamp_max(n-1)
    px,py=uv.unbind(-1)
    col=rig.range[None,None,None,:]
    row=rig.range[None,None,:,None]
    rx=col-torch.gather(px,2,idx).reshape(b,3,WIDTH,WIDTH)
    ry=row-torch.gather(py,2,idx).reshape(b,3,WIDTH,WIDTH)
    amp=(-.5*(rx.square()+ry.square())/(1.14**2)).exp().flatten(2)
    visible=occupied
    ranged=occupied
    if rng is not None:
        bar=draw(1,1)*float(WIDTH)
        hidden=((col-bar).abs()<(22 if stress else 8)).expand(-1,-1,WIDTH,-1).flatten(2)
        lost=draw(n)<(.32 if stress else .11)
        missing=draw(n)<(.19 if stress else .065)
        visible=visible&~hidden&~torch.gather(lost,2,idx)
        ranged=visible&~torch.gather(missing,2,idx)
        amp=amp+draw(WIDTH*WIDTH,normal=True)*(.014 if stress else .006)
    amp=amp*visible
    body=rig.flag[idx]
    rgb=torch.stack((torch.where(body,218.,66.)*amp,torch.where(body,109.,218.)*amp,
                     torch.where(body,52.,180.)*amp),-1)
    rgb=(rgb+12.).round().clamp(0,255).byte().reshape(b,3,WIDTH,WIDTH,3)
    depth=torch.where(ranged,buf//256,0).reshape(b,3,WIDTH,WIDTH)
    return ImageSet(step,rgb,depth)


def take_images(rig,truth,stage,group,index):
    from scenes13 import GROUPS
    base=2_103_000_000+stage*1_000_000+GROUPS.index(group)*10000+index*10
    return [raster(rig,truth["x"][:,t//4],t,base+j,group=="stress",4 if stage==14 else 1)
            for j,t in enumerate(DATES)]
