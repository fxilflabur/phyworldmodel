"""Subpixel image Observer: spatial scan-line tokens and masked causal video tokens."""
import torch
from torch import nn
from transformer4 import Temporal
from camera9 import MODES,SEQ,patches,visible_from_pixels,analytic
from observer7 import Packet


class VisualTracker(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("access",torch.tensor([[1.,0.],[1.,0.],[0.,1.],[1.,1.]]),persistent=False)
        self.scan=Temporal(14,16,14)
        self.time=Temporal(26,32,5)
        self.read=nn.Sequential(nn.LayerNorm(32),nn.Linear(32,3))
        nn.init.normal_(self.read[-1].weight,std=.003)
        nn.init.zeros_(self.read[-1].bias)

    def spatial(self,a,mode,ref):
        mask=self.access[MODES.index(mode)]
        b,n=a["flux"].shape[:2]
        pixels=a["pixels"].float()*mask[None,None,:,None,None]
        tok=self.scan(pixels.transpose(2,3).reshape(b,n,14,14))
        dx=a["offset"].float()*mask[:,None]
        flux=a["flux"].float()*mask
        has=flux>1.2
        flag=has.any(-1,keepdim=True).float()
        record=torch.cat((tok.float(),dx.flatten(2)*24.,flux/6.,a["phase"].float(),flag,
                          torch.full_like(flag,float(ref))),-1)
        return record

    def predict(self,sequence,now,origin,mode):
        flags=visible_from_pixels(now)
        allow=self.access[MODES.index(mode)].bool()
        visible=flags&allow
        if mode=="S":
            seq=sequence[-1][:,:,None].expand(-1,-1,5,-1)
        else:
            seq=torch.stack([sequence[0]]*(5-len(sequence))+sequence,2)
        context=self.time(seq)
        z=self.read(context).float()
        weights=visible.float()*now["flux"].float()
        # A painted marker need not sit at the physical centre. Only video methods use the first view.
        bias=0. if mode=="S" else origin["offset"].float()
        offset=((now["offset"].float()-bias)*weights[...,None]).sum(2)/weights.sum(2,keepdim=True).clamp_min(.1)
        dx=offset+.018*z[...,:2].tanh()
        return dx,z[...,2],visible.any(-1)

    def forward(self,tape,mode):
        sequence=[]
        outputs=[]
        for j,a in enumerate(tape):
            sequence.append(self.spatial(a,mode,j==0))
            if j:
                outputs.append(self.predict(sequence,a,tape[0],mode))
        return outputs


class VideoInput:
    def __init__(self,prior32,frame,tracker,mode):
        if mode not in (*MODES,"A") or frame.frame!=32:
            raise ValueError("Need reference frame 32 and a supported camera path")
        self.origin=patches(prior32,frame)
        self.mode=mode
        self.model=tracker
        self.history=[] if mode=="A" else [tracker.spatial(self.origin,mode,True)]
        self.t=32

    def packet(self,m,x,image):
        if image.frame<=self.t or image.frame not in SEQ:
            raise ValueError("Only an available new frame may be consumed")
        a=patches(x,image)
        if self.mode=="A":
            delta,seen=analytic(a,self.origin)
        else:
            self.history.append(self.model.spatial(a,self.mode,False))
            delta,logit,strong=self.model.predict(self.history,a,self.origin,self.mode)
            seen=strong&(logit>=0.)
        self.t=image.frame
        xy=torch.where(seen[...,None],x+delta,0.)
        empty=seen.new_zeros((len(x),m.e))
        return Packet(self.t,seen,xy,empty,empty)
