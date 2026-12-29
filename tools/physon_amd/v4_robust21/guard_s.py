"""Causal image-plane checks. No true slip flags, true times or internal labels are inputs."""
import torch
from common import solid
from rig13 import raster,ImageSet,WIDTH,PITCH
from stream21 import Live,probability,emit,candidates
from matter16 import lab
from memory22 import jump


def align(im,px):
    """Read the camera at an estimated integer displacement. Out-of-frame pixels are empty."""
    b=len(im.rgb)
    q=torch.arange(WIDTH,device=px.device)
    x=q[None,None,None,:]+px[:,:,0,None,None]
    y=q[None,None,:,None]+px[:,:,1,None,None]
    keep=(x>=0)&(x<WIDTH)&(y>=0)&(y<WIDTH)
    ids=(y.clamp(0,WIDTH-1)*WIDTH+x.clamp(0,WIDTH-1)).flatten(2)
    rgb=im.rgb.flatten(2,3).gather(2,ids[...,None].expand(-1,-1,-1,3)).reshape_as(im.rgb)
    z=im.z.int().flatten(2).gather(2,ids).reshape_as(im.z)
    return ImageSet(im.step,rgb.masked_fill(~keep[...,None],0),z.masked_fill(~keep,0))


def residual_pixels(rig,x,im):
    """Robust component medians of observed marker displacement, measured in each camera separately."""
    im.check(len(x),x.device)
    vector,weight,_,_=rig.read(x,im)
    nominal,expected,_,_=rig.read(x,raster(rig,x,im.step))
    delta=torch.einsum("bvnc,vkc->bvnk",vector-nominal,rig.axes[:,:2])*PITCH
    valid=(weight>.25)&(expected>.25)
    count=valid.sum(-1)
    values=delta.masked_fill(~valid[...,None],1.e4).sort(2).values
    at=((count-1).clamp_min(0)//2)[...,None,None].expand(-1,-1,1,2)
    median=values.gather(2,at).squeeze(2)
    return torch.where((count>=8)[...,None],median,0.)


def guard(rig,x,im,mode,limit):
    med=residual_pixels(rig,x,im)
    trigger=med.abs().amax(-1)>=limit
    shift=torch.where(trigger[...,None],med.round().long(),0).clamp(-4,4)
    if mode=="register":
        out=align(im,shift)
    elif mode=="drop":
        out=ImageSet(im.step,im.rgb.masked_fill(trigger[:,:,None,None,None],0),im.z.masked_fill(trigger[:,:,None,None],0))
    elif mode=="off":
        out=im
    else:
        raise ValueError(mode)
    return out,trigger,med


def measure(x):
    # Running quality depends only on optical support. Never condition on the panel name.
    visible=x[...,18].mean(2)
    denominator=torch.arange(1,x.shape[1]+1,device=x.device,dtype=x.dtype)
    return visible.cumsum(1)/denominator


def combine(x,old,new,option):
    threshold,blend,rho=option
    quality=measure(x)
    mix=blend if rho<=0. else torch.where(quality<rho,1.,blend)
    return old+(new-old)*mix


class Guarded(Live):
    """Original FT18R first detector, registered packets and noise-adapted second detector."""
    def __init__(self,app,m,rig,p,z,baseline,adapted,config):
        super().__init__(app,m,rig,p,z,baseline,config["option"][0],config["gain"])
        self.camera=rig
        self.forecast=m.world(p,solid(app),z["material"],z["absent"])
        self.new=adapted
        self.config=config
        self.checked=[]

    @torch.no_grad()
    def push(self,packet):
        from stream21 import latest
        from volume13 import DATES
        if self.closed or len(self.rows)>=8 or packet.step!=DATES[len(self.rows)]:
            raise ValueError("Invalid exposure order")
        self.forecast.advance(packet.step)
        im,flags,med=guard(self.camera,self.forecast.x,packet,*self.config["guard"])
        self.checked.append((flags,med))
        self.stream.frame(im)
        self.rows.append(latest(self.stream))
        x=torch.stack(self.rows,1)
        z,a=self.net(x)
        y,b=self.new(x)
        merged=combine(x,probability(z),probability(y),self.config["option"])
        fired,repeated=emit(x,merged,self.cut)
        self.decisions.append(torch.stack((fired[:,-1].float(),repeated[:,-1].float(),merged[:,-1]),1))
        _,blend,rho=self.config["option"]
        alpha=torch.where(measure(x)[:,-1]<rho,1.,float(blend))[:,None,None]
        motion=a[:,-1]+(b[:,-1]-a[:,-1])*alpha
        move=lab(motion.reshape(len(x),self.m.bound,2,3),self.stream.frame0.axes)
        move=move*repeated[:,-1,None,None,None]*self.gain
        w=self.stream.w
        dx,dv=torch.zeros_like(w.x),torch.zeros_like(w.v)
        dx[:,:self.m.bound],dv[:,:self.m.bound]=move[:,:,0],move[:,:,1]
        self.jumps.append(jump(w,dv,dx))
        return self.decisions[-1].clone()
