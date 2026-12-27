"""Multi-view attention, causal temporal attention and a bounded state correction."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Residual
from volume13 import Chamber,DATES,DT

# Three observations per body and date. Channels 0..2 are calibrated displacement residuals.
DVIEW=20
VIEWS=("multi","single","second","third","rgb","fixed","early","memoryless","log","open","ideal")


class CausalBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.post=Residual(width)
        self.heads=width//8

    def forward(self,z,causal=True):
        b,n,w=z.shape
        q,k,v=self.qkv(self.norm(z)).view(b,n,3,self.heads,8).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=causal)
        return self.post(z,y.transpose(1,2).reshape(b,n,w))


class MultiView(nn.Module):
    """An explicit three-camera token set per body, followed by a time Transformer."""
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(DVIEW,48)
        self.prior=nn.Parameter(torch.randn(48)*.04)
        self.norm=nn.LayerNorm(48)
        self.key=nn.Linear(48,96)
        self.query=nn.Linear(48,48)
        self.merge=Residual(48)
        self.clock=nn.Parameter(torch.randn(1,8,48)*.065)
        self.temporal=nn.Sequential(CausalBlock(48),CausalBlock(48))
        self.gains=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,8))
        nn.init.normal_(self.gains[-1].weight,std=.008)
        nn.init.zeros_(self.gains[-1].bias)

    def forward(self,token):
        # B x time x two bodies x cameras x channels. No information flows across batches.
        b,n=token.shape[:2]
        obs=token.transpose(1,2).reshape(b*2*n,3,DVIEW)
        valid=(obs[...,3]>0)
        y=self.embed(obs)
        base=(y*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)+self.prior
        q=self.query(self.norm(base)).reshape(-1,1,6,8)
        k,v=self.key(self.norm(y)).reshape(-1,3,2,6,8).unbind(2)
        score=((k*q).float().sum(-1)*.35355339)
        weights=score.masked_fill(~valid[...,None],-1e6).softmax(1)*valid[...,None]
        z=self.merge(base,(weights[...,None]*v).sum(1).flatten(1).to(y.dtype))
        pos=z.reshape(b*2,n,48)+self.clock[:,:n]
        head=self.gains(self.temporal(pos)).float().view(-1,8)
        shift=(weights.mean(-1,keepdim=True)*obs[...,:3].float()).sum(1)
        dx=(head[:,0:1]+.88).sigmoid()*1.10*shift+.38*head[:,2:5].tanh()
        dv=(head[:,1:2]-.35).sigmoid()*1.10*shift/obs[:,0,16:17].float().clamp_min(.40)+.50*head[:,5:8].tanh()
        # Input shift is scaled by 32. Velocity has a separate 0.16-unit output scale.
        delta=torch.cat((dx/32.,dv*.16),-1)*valid.any(1,keepdim=True)
        return delta.view(b,2,n,6).transpose(1,2),weights.mean(-1).view(b,2,n,3).transpose(1,2)


def extract(rig,x,v,step,last,first_hit,packet,mode,repeat):
    """Reduce the measured point residuals using robust body statistics, one record per view."""
    rgb=mode=="rgb"
    selected=packet.select(mode)
    vec,w,flux,peak=rig.read(x,selected,rgb,repeat)
    # Two iterations of bounded influence prevent an occluding marker dominating a body.
    mass=w[:,None]*rig.bodies[None,:,None]
    def avg(weight,value):
        return (weight[...,None]*value).sum(-2)/weight.sum(-1).clamp_min(.2)[...,None]
    center=avg(mass,vec[:,None])
    for _ in range(2):
        noise=(vec[:,None]-center[:,:,:,None]).square().sum(-1)
        weight=mass/(1.+noise/.0012)
        center=avg(weight,vec[:,None])
    count=(mass>0).sum(-1).float()
    reliable=(count>=3)&(weight.sum(-1)>1.)
    spread=avg(weight,(vec[:,None]-center[:,:,:,None]).square()).clamp_min(0.).sqrt()
    m=rig.mesh
    axis=rig.axes[:,2].view(1,1,3,3).expand(len(x),2,-1,-1)
    speed=body_mean(m,v)[:,:,None,:].expand(-1,-1,3,-1)
    status=(first_hit<=step).float().view(-1,1,1).expand_as(count)
    kind=rig.bodies[:,0].view(1,2,1).expand_as(count)
    const=lambda a:torch.full_like(count,float(a))
    feature=torch.cat((center*32.,reliable.float()[...,None],spread*26.,axis,
           (count/32.)[...,None],(weight.sum(-1)/count.clamp_min(1.))[...,None],
           speed*.5,status[...,None],const((step-last)*DT*32.*.16)[...,None],
           kind[...,None],const(step/96.)[...,None],const(rgb)[...,None]),-1)
    assert feature.shape[-1]==DVIEW
    return feature,count


def body_mean(m,a):
    return torch.stack((a[:,:m.bound].mean(1),a[:,m.bound:].mean(1)),1)


def fixed(token,a=.84,b=.43):
    valid=token[...,3:4]
    weight=valid/valid.sum(-2,keepdim=True).clamp_min(1)
    dx=(weight*token[...,:3]/32.).sum(-2)
    interval=token[:,:,0,16:17]/(32.*.16)
    return torch.cat((dx*a,dx*b/interval),-1),weight.squeeze(-1)


class Stream3:
    """Incremental inference. Each call takes a single already-arrived image triple."""
    def __init__(self,rig,net,observer,initial,mode="multi",repeat=1,alpha=.84,beta=.43):
        if mode not in VIEWS or net is None or (observer is None and mode not in ("open","fixed","ideal")):
            raise ValueError("Missing model or unknown observer")
        self.rig=rig
        self.m=rig.mesh
        self.world=Chamber(self.m,initial,net)
        self.model=observer
        self.mode=mode
        self.repeat=repeat
        self.alpha,self.beta=alpha,beta
        self.records=[]
        self.tracks=[]
        self.last=0
        self.closed=False

    def frame(self,packet):
        step=packet.step
        if self.closed or step not in DATES or step<=self.last or self.mode in ("open","ideal"):
            raise ValueError("A new causal packet is required")
        packet.check(len(self.world.x)//self.repeat,self.rig.device)
        w=self.world
        w.advance(step)
        tok,count=extract(self.rig,w.x,w.v,step,self.last,w.hit,packet,self.mode,self.repeat)
        self.records.append(tok)
        if self.mode=="fixed":
            delta,weight=fixed(tok,self.alpha,self.beta)
        else:
            seq=torch.stack(self.records[-1:] if self.mode=="memoryless" else self.records,1)
            delta,weight=self.model(seq)
            delta,weight=delta[:,-1],weight[:,-1]
        # The initially resting target has no external excitation before first contact.
        mobile=torch.stack((w.hit<=step,torch.ones_like(w.hit,dtype=torch.bool)),1)
        delta=delta*mobile[...,None]
        dx,dv=delta[...,:3].clamp(-.22,.22),delta[...,3:].clamp(-.40,.40)
        prior=body_mean(self.m,torch.cat((w.x,w.v),-1))
        self.tracks.append((step,prior,count,weight,delta))
        if self.mode!="log":
            w.assimilate(dx[:,self.m.right.long()],dv[:,self.m.right.long()])
        self.last=step

    def finish(self):
        if self.closed:
            raise ValueError("Stream is closed")
        self.closed=True
        y=self.world.finish()
        if self.tracks:
            y.update(tokens=torch.stack(self.records,1),
                     visits=[r[0] for r in self.tracks])
            for j,k in enumerate(("pre","seen","mix","delta"),1):
                y[k]=torch.stack([q[j] for q in self.tracks],1)
        return y


@torch.no_grad()
def predict(rig,net,observer,initial,packets,mode="multi",repeat=1,alpha=.84,beta=.43):
    stream=Stream3(rig,net,observer,initial,mode,repeat,alpha,beta)
    if mode not in ("open","ideal"):
        for item in packets:
            if mode=="early" and item.step>32:
                break
            stream.frame(item)
    return stream.finish()
