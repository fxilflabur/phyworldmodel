"""Robust optical re-centering, scan/video attention and learned uncertainty for degraded markers."""
import torch
from torch import nn
from camera9 import SEQ,MODES,patches,offsets,PITCH,visible_from_pixels
from tracker9 import VisualTracker
from observer7 import Packet
from engine7 import World


def robust(a):
    # Fit a marker with the calibrated optical width. Reject background ringing rather than
    # attributing every nonzero sample near the boundary to motion of the marker.
    pix=a["pixels"].float()[...,:7,:].flatten(-2)
    axis=offsets(3,pix.device).float()
    q=pix.pow(2.)
    mu=(q@axis)/q.sum(-1,keepdim=True).clamp_min(.1)
    for _ in range(2):
        dist=(mu.square().sum(-1,keepdim=True)+axis.square().sum(-1)-2.*(mu@axis.T)).clamp_min_(0.)
        profile=(-.5*dist).exp()
        # A clipped Gaussian is insensitive to the faint ringing left by JPEG.
        w=profile*pix
        next_mu=w@axis/w.sum(-1,keepdim=True).clamp_min(.1)
        mu=(2*next_mu-mu).clamp(-3.,3.)
    shift=(mu+a["phase"].float()[:,:,None])/pix.new_tensor(PITCH)
    return dict(a,offset=shift)


class RobustVision(VisualTracker):
    def __init__(self):
        super().__init__()
        self.read=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,4))
        nn.init.normal_(self.read[-1].weight,std=.003)
        nn.init.zeros_(self.read[-1].bias)

    def estimate(self,history,now,origin,mode):
        visible=visible_from_pixels(now)&self.access[MODES.index(mode)].bool()
        sequence=torch.stack([history[0]]*(5-len(history))+history,2)
        z=self.read(self.time(sequence)).float()
        w=visible.float()*now["flux"].float()
        # Prefer the independent range measurement where it exists.
        w=torch.stack((w[...,0],w[...,1]*3.5),-1)
        coarse=((now["offset"]-origin["offset"])*w[...,None]).sum(2)/w.sum(2,keepdim=True).clamp_min(.05)
        sigma=(.002*z[...,3].clamp(-1.7,2.5).exp())
        return coarse+.012*z[...,:2].tanh(),z[...,2],visible.any(-1),sigma

    def forward(self,tape,mode):
        history=[]
        updates=[]
        for j,a in enumerate(tape):
            history.append(self.spatial(a,mode,j==0))
            if j:
                updates.append(self.estimate(history,a,tape[0],mode))
        return updates


class Stream12:
    def __init__(self,x,frame,net,mode,policy="gate",tolerance=.003):
        if mode not in ("V","VD") or frame.frame!=32 or policy not in ("gauss","net","gate"):
            raise ValueError("Calibrated reference and supported tracker required")
        self.mode=mode
        self.kind=policy
        self.ref=robust(patches(x,frame))
        self.net=net
        self.level=tolerance
        self.tokens=[] if policy=="gauss" else [net.spatial(self.ref,mode,True)]
        self.conf=[]
        self.time=32

    def packet(self,m,x,frame):
        if frame.frame<=self.time or frame.frame not in SEQ:
            raise ValueError("Noncausal packet")
        self.time=frame.frame
        a=robust(patches(x,frame))
        if self.kind=="gauss":
            valid=visible_from_pixels(a)
            if self.mode=="V":
                valid[...,1]=False
            w=valid.float()*a["flux"]
            w[...,1]*=3.5
            diff=((a["offset"]-self.ref["offset"])*w[...,None]).sum(2)/w.sum(2,keepdim=True).clamp_min(.05)
            seen=valid.any(-1)
            sd=torch.zeros_like(seen,dtype=torch.float32)
        else:
            self.tokens.append(self.net.spatial(a,self.mode,False))
            diff,logit,use,sd=self.net.estimate(self.tokens,a,self.ref,self.mode)
            seen=use&(logit>=0.)
        gain=1./(1.+(sd/self.level).square()) if self.kind=="gate" else torch.ones_like(sd)
        # This attenuates only the displacement residual. No privileged velocity is passed.
        xy=torch.where(seen[...,None],x+diff*gain[...,None],0.)
        self.conf.append(torch.stack((sd,gain),-1))
        empty=seen.new_zeros((len(x),m.e))
        return Packet(self.time,seen,xy,empty,empty)


@torch.no_grad()
def rollout12(m,base,entry,view,series,net,mode,policy="gate",tolerance=.003):
    if tuple(a.frame for a in series)!=SEQ:
        raise ValueError("Five ordered images required")
    w=World(m,base,entry[0],*view,"RISK",entry[2])
    stream=Stream12(w.x,series[0],net,mode,policy,tolerance)
    received=[]
    for frame in series[1:]:
        w.advance(frame.frame)
        p=stream.packet(m,w.x,frame)
        w.observe(p)
        received.append(p)
    w.advance(64)
    result=w.output()
    result.update(measurements=received,confidence=torch.stack(stream.conf,1))
    return result
