"""Forecast probabilities and the relative losses of four unmodified physical worlds."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal,Residual

KEYS=("sequence","token","context","votes")
OFFSETS=(.001,.25,.5,1.)


class Exchange(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.residual=Residual(width)

    def forward(self,x):
        b,n,w=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(b,n,3,4,w//4).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,w)
        return self.residual(x,y)


class Calibrator(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=Temporal(10,32,4)
        self.embedding=nn.Linear(32+16+30,48)
        self.particle=nn.Linear(30,48)
        self.compare=Exchange()
        self.aggregate=Exchange()
        self.bank=Exchange()
        self.events=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,2))
        self.utility=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,4))
        self.register_buffer("offset",torch.tensor(OFFSETS))
        for k in (self.events,self.utility):
            nn.init.normal_(k[-1].weight,std=.01)
            nn.init.zeros_(k[-1].bias)

    def forward(self,sequence,token,context,votes):
        b,e=token.shape[:2]
        t=self.time(sequence.float().view(b,e*4,4,10)).reshape(b,e,4,-1).float()
        features=torch.cat((t,token.float(),context[:,None].float().expand(-1,e,-1,-1)),-1)
        mixed=self.compare(self.embedding(features).view(b*e,4,48)).view(b,e,4,48)
        per_state=mixed.transpose(1,2)
        state=self.particle(context.float())
        sequence=torch.cat((state[:,:,None],per_state),2).reshape(b*4,e+1,48)
        state=self.aggregate(sequence)[:,0].view(b,4,48)
        delta=self.utility(self.bank(state)).float().tanh()
        adjustment=self.events(mixed.mean(2)).float()
        vote=votes.float().mean(2)
        live=1.-token[...,:2].float().sum(-1).mean(2)
        logit=(.012+.976*torch.stack((vote,live),-1)).logit()
        return adjustment+logit,delta


def objective(net,d,ids):
    logits,estimated=net(*(d[k][ids] for k in KEYS))
    actual=d["actual"][ids].float()
    eligible=d["eligible"][ids].float()
    pr,pa=logits.sigmoid().unbind(-1)
    visible=pr*pa
    bce=F.binary_cross_entropy_with_logits
    conditional=bce(logits[...,0],actual,reduction="none")
    alive=bce(logits[...,1],eligible)
    risk=(conditional*eligible).mean()+.27*alive+.8*(visible-actual).square().mean()
    cost=(d["state_cost"][ids]+net.offset).log()
    signed=(cost-cost.mean(1,keepdim=True)).clamp(-1.,1.)
    loss=F.smooth_l1_loss(estimated,signed,beta=.15)
    return risk+.65*loss
