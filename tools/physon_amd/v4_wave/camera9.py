"""Calibrated orthographic RGB-D raster. The inverse accepts pixels and a predicted search centre."""
import torch
from dataclasses import dataclass

WIDTH=512
PITCH=(11.,10.56)
ORIGIN=255.5
SEQ=(32,36,40,44,48)
MODES=("S","V","D","VD")


@dataclass(frozen=True)
class CameraFrame:
    frame:int
    rgb:torch.Tensor
    depth:torch.Tensor

    def validate(self,b):
        if self.frame not in SEQ or self.rgb.dtype!=torch.uint8 or self.rgb.shape!=(b,WIDTH,WIDTH,3):
            raise ValueError("Expected a calibrated 512 x 512 RGB image")
        if self.depth.shape!=(b,WIDTH,WIDTH) or self.depth.dtype not in (torch.int32,torch.int64,torch.uint16):
            raise ValueError("Depth must be a 16-bit scaled integer image")
        if self.depth.device!=self.rgb.device:
            raise ValueError("Mismatched devices")


def projection(x):
    return x*x.new_tensor(PITCH)+ORIGIN


def plane(row):
    return 52.+.28*((row.float()-ORIGIN)/PITCH[1])


def offsets(r,device):
    axis=torch.arange(-r,r+1,device=device)
    yy,xx=torch.meshgrid(axis,axis,indexing="ij")
    return torch.stack((xx.flatten(),yy.flatten()),-1)


def patches(x,frame):
    """Centres use the current prediction (frame 32 uses its exact, public calibration)."""
    b,n=x.shape[:2]
    frame.validate(b)
    base=projection(x)
    delta=offsets(3,x.device)
    ij=base.round().long()[:,:,None]+delta
    u,v=ij.unbind(-1)
    ok=(u>=0)&(v>=0)&(u<WIDTH)&(v<WIDTH)
    ix=(v.clamp(0,WIDTH-1)*WIDTH+u.clamp(0,WIDTH-1))
    idx=torch.arange(b,device=x.device)[:,None,None]
    rgb=frame.rgb.reshape(b,-1,3)[idx,ix].float()
    depth=frame.depth.int().view(b,-1)[idx,ix].float()
    gray=((rgb.mean(-1)-18.)/180.).clamp(0.,1.5)
    bump=((plane(v)-depth/1024.)/.42).clamp(0.,1.5)
    signals=torch.stack((torch.where(ok,gray,0.),torch.where(ok&(depth>0),bump,0.)),2)
    signals=torch.where(signals>.027,signals,0.)
    amount=signals.sum(-1)
    weights=signals/amount[...,None].clamp_min(.005)
    centroid=torch.einsum("bncp,pi->bnci",weights,delta.float())
    centre=base.round()-base
    disp=(centroid+centre[:,:,None,:])/x.new_tensor(PITCH)
    # Image-space response profiles retain both horizontal and vertical subpixel information.
    image=signals.view(b,n,2,7,7)
    stripes=torch.cat([image,image.transpose(-1,-2)],3)
    return dict(pixels=stripes,offset=disp,flux=amount,phase=centre)


def visible_from_pixels(a):
    return a["flux"]>1.2


def analytic(a,template):
    vis=visible_from_pixels(a)
    w=a["flux"]*vis
    obs=(a["offset"]-template["offset"])
    dx=(obs*w[...,None]).sum(-2)/w.sum(-1,keepdim=True).clamp_min(.1)
    return dx,vis.any(-1)
