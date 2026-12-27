"""Offline synthetic sensor. No ground-truth tracks or IDs are stored in the camera stream."""
import torch
from camera9 import CameraFrame,WIDTH,SEQ,projection,plane,offsets


def scatter_gaussian(points,amplitude,offset):
    b,n=points.shape[:2]
    center=points.round().long()
    ij=center[:,:,None]+offset
    gap=ij.float()-points[:,:,None]
    signal=(-.5*gap.square().sum(-1)).exp()*amplitude[...,None]
    u,v=ij.unbind(-1)
    use=(u>=0)&(u<WIDTH)&(v>=0)&(v<WIDTH)
    target=(v.clamp(0,WIDTH-1)*WIDTH+u.clamp(0,WIDTH-1)).flatten(1)
    image=signal.new_zeros((b,WIDTH*WIDTH))
    image.scatter_reduce_(1,target,(signal*use).flatten(1),reduce="amax",include_self=True)
    return image.view(b,WIDTH,WIDTH)


@torch.no_grad()
def raster(x,seed,stress=False):
    """Five actual images. The final tensor of eligibility labels is for fitting/scoring only."""
    assert x.ndim==4 and x.shape[1:]==(5,1600,2)
    b,n=len(x),x.shape[2]
    device=x.device
    gen=torch.Generator(device=device).manual_seed(seed)
    def noise(*shape):
        return torch.randn((b,*shape),generator=gen,device=device)
    def rand(*shape):
        return torch.rand((b,*shape),generator=gen,device=device)
    # Paint is slightly off centre, consistently across frames. Geometry does not share this bias.
    paint=(noise(n,2)*(.13 if stress else .065)).clamp(-.28,.28)
    strength=.65+rand(n)*.38
    tilt=torch.arange(WIDTH,device=device)[None,:,None]
    tile=offsets(4,device)
    frames=[]
    flags=[]
    for j,t in enumerate(SEQ):
        p=projection(x[:,j])
        # Independently missing color and range plus a common moving occluder.
        block=(p[...,0]-(120+rand(1)*270)).abs()<(66 if stress else 29)
        color=(rand(n)<(.55 if stress else .78))&~block
        rng_ok=(rand(n)<(.48 if stress else .71))&~block
        if j==0:
            color[:]=True
            rng_ok[:]=True
        mask=torch.stack((color,rng_ok),-1)
        ink=scatter_gaussian(p+paint,strength*color,tile)
        z=scatter_gaussian(p,rng_ok.float(),tile)
        rgb=(18.+ink[...,None]*x.new_tensor([195.,185.,160.])+noise(WIDTH,WIDTH,3)*(2.7 if stress else 1.1))
        rgb=rgb.round().clamp(0,255).byte()
        depth=plane(tilt)-.42*z+noise(WIDTH,WIDTH)*(.003 if stress else .0012)
        depth=(depth*1024).round().clamp(1,65535).int()
        frames.append(CameraFrame(t,rgb,depth))
        flags.append(mask)
    return frames,torch.stack(flags,1)


def captured(motion,seed,stress=False):
    return raster(motion[:,list(SEQ)],seed,stress)
