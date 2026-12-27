"""One final innovation test at the sensor deadline. Earlier updates are unchanged."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal,Residual
from observer13 import CausalBlock
from monitor18 import Online,features,decisions
from matter16 import lab
from local15 import context,zero_center


class Terminal(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=Temporal(35,48,4)
        self.merge=nn.Linear(48+35+35+12,64)
        self.space=CausalBlock(64)
        self.query=nn.Parameter(torch.randn(8,8)*.25)
        self.act=nn.Linear(64,128)
        self.norm=nn.LayerNorm(64)
        self.reduce=Residual(64)
        self.tail=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,1))
        self.motion=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,6))

    def forward(self,z):
        # B x exposure x site x (calibration, predicted dynamics, projected optical residuals).
        a=z[:,-1]
        diff=a-z[:,-2]
        previous=z[:,-2]-z[:,-3]
        acceleration=diff[...,6:18]-(4./3.)*previous[...,6:18]
        token=self.time(z[:,-4:].transpose(1,2))
        y=self.space(self.merge(torch.cat((token.float(),a,diff,acceleration),-1)),False)
        b,n=token.shape[:2]
        key,val=self.act(self.norm(y)).view(b,n,2,8,8).unbind(-3)
        weight=(key*self.query).float().sum(-1).mul(.35355).softmax(1)
        pooled=(val*weight[...,None]).sum(1).flatten(1)
        score=self.tail(self.reduce(self.query.reshape(1,64).expand(b,-1),pooled)).float().flatten()
        motion=self.motion(y).float()
        delta=a[...,9:12]/30.+.045*motion[...,:3].tanh()
        velocity=diff[...,9:12]/3.6+.35*motion[...,3:].tanh()
        change=torch.cat((delta,velocity),2)
        return score,change-change.mean(1,keepdim=True)


class TerminalStream(Online):
    def __init__(self,geom,rig,net,p,est,point,gate,settings,head,terminal):
        super().__init__(geom,rig,net,p,est,point,gate,settings)
        self.last_model=head
        self.terminal=terminal
        self.proposal=None

    @torch.no_grad()
    def frame(self,packet):
        if packet.step!=96:
            return super().frame(packet)
        if self.done or self.last!=80 or len(self.history)!=7:
            raise ValueError("All prior measurements must arrive first")
        w,m=self.w,self.m
        packet.check(len(w.x),w.x.device)
        self.dry.advance(96)
        self.history.append(features(self.frame0.inspect(self.dry,packet,80,self.material)))
        z=torch.stack(self.history,1)
        flags,at,prob,rms=decisions(z,self.gate(z),self.opt,self.method)
        confidence,innovation=self.last_model(z)
        confidence=confidence.sigmoid()
        valid=(z[:,-1,:,18]>0.).sum(1)>=6
        threshold,blend,amplifier=self.terminal
        new=valid&~flags[:,:-1].any(1)&(confidence>=threshold)
        active=flags[:,-1]|new
        w.advance(96)
        obs=self.frame0.inspect(w,packet,80,self.material)
        self.records.append(obs)
        state,camera=context(self.records)
        dx,dv=self.net(state,camera,w.live).split(3,-1)
        dx=zero_center(m,(dx*self.setting[0]).clamp(-.12,.12))
        dv=zero_center(m,(dv*self.setting[1]).clamp(-.5,.5))
        last=torch.cat((dx,dv),2)
        extra=torch.zeros_like(last)
        extra[:,:150,:3]=innovation[...,:3].clamp(-.12,.12)
        extra[:,:150,3:]=(innovation[...,3:]*amplifier).clamp(-.60,.60)
        # Keep the original turn-on if it fired earlier, and do not touch the striker.
        mixed=torch.lerp(last,zero_center(m,extra),blend)
        applied=torch.where(new[:,None,None],mixed,last)
        change=lab(applied.reshape(len(z),m.n,2,3),self.frame0.axes).flatten(-2)
        change=change*(active[:,None,None]&~m.right.bool()[None,:,None])
        w.assimilate(change[...,:3],change[...,3:])
        self.changes.append((96,change,obs["mask"]))
        self.audit.append(torch.stack((active.float(),prob[:,-1],rms[:,-1]),1))
        self.proposal=torch.stack((confidence,new.float()),1)
        self.last=96

    def finish(self):
        y=super().finish()
        if self.proposal is not None:
            y["terminal"]=self.proposal
        return y


def train_loss(d):
    def evaluate(net,i):
        logits,change=net(d["signal"][i])
        label=d["event"][i]
        err=change-d["target"][i].float()
        dx,dv=err.split(3,-1)
        rho=lambda x:((1.+x.square()).sqrt()-1.).mean((1,2))
        penalty=.50*rho(dx*75.)+.40*rho(dv*9.)+.25*rho((dx+.18*dv)*45.)
        bce=F.binary_cross_entropy_with_logits(logits,label,reduction="none")
        return (bce+penalty*(.1+.9*label)).mean()
    return evaluate
