"""FT23. Predict new fracture time near competing live bonds, separately from initial gaps."""
import torch
from torch import nn
from torch.nn import functional as F
from transformer4 import Temporal
from observer13 import CausalBlock
from reconcile20 import Reconciled
from actions19 import setup,finish

SLOTS=24
BEGIN=24


class TimeHead(nn.Module):
    """Causal constitutive attention and spatial attention among the currently most tensile edges."""
    def __init__(self):
        super().__init__()
        self.history=Temporal(5,32,4)
        self.merge=nn.Linear(32+32,48)
        self.spatial=CausalBlock(48)
        self.out=nn.Sequential(nn.LayerNorm(48),nn.Linear(48,7))

    def forward(self,x,history):
        h=self.history(history)
        y=self.spatial(self.merge(torch.cat((h.float(),x),2)),False)
        z=self.out(y).float()
        shift=.012*z[...,0].tanh()
        width=.0008+.011*torch.sigmoid(z[...,1])
        margin=x[...,0]*.01
        hazard=(margin+shift)/width
        return shift,hazard,z[...,2:]


def objective(model,d,ix):
    x=d["context"][ix].float()
    h=d["history"][ix].float()
    target=d["target"][ix].float()
    shift,hazard,aux=model(x,h)
    valid=d["live"][ix].float()
    exist=valid*(1.-target[...,5])
    bce=lambda a,b:F.binary_cross_entropy_with_logits(a,b,reduction="none")
    # Targets are generated only after the unmodified forecast has finished.
    # New breaks, the time interval, and initial hidden gaps are distinct labels.
    core=bce(hazard,target[...,0])
    timed=bce(aux[...,:4],target[...,1:5]).mean(-1)
    weight=1.+1.5*target[...,3]+.8*target[...,4]
    penalty=shift.square()*250.
    return (((core+.6*timed+penalty)*exist*weight).sum()+.18*(bce(aux[...,4],target[...,5])*valid).sum())/valid.sum().clamp_min(1.)


class Clock(Reconciled):
    def attach(self,model=None,option=None,collect=False):
        self.model=model
        self.option=option
        self.collect=collect
        self.changes=[]
        self.traces=[]
        m=self.base
        self.basis=(m.ref[m.b]-m.ref[m.a])/m.rest[:,None]
        self.centroid=(m.ref[m.a]+m.ref[m.b])*.5
        self.index=torch.arange(len(self.w.x),device=m.device)[:,None]
        return self

    def select(self,k,c,v,history):
        m=self.base
        strain=history[:,:,-1,0]*.125
        speed=history[:,:,-1,1]*1.25
        eligible=self.w.live & self.region
        attention=(strain+.012*speed.clamp(0.,2.5)/m.rest)/c
        ix=attention.masked_fill(~eligible,-1.e6).topk(SLOTS,dim=1).indices
        B=self.index
        grab=lambda z:z[B,ix]
        a,b=m.a[ix],m.b[ix]
        u,w=self.material[B,a],self.material[B,b]
        su,sw=self.spread[B,a],self.spread[B,b]
        h=history[B,ix]
        st,crit,op=grab(strain),grab(c),grab(speed)
        props=self.w.mat[B,ix]
        base=props[...,0]
        info=(100.*(st-crit),12.*st,op,(crit-.08)*35.,(base-35.)/15.,
              grab(k)/base-1.,(grab(v)-.45)*5.,(props[...,1]-crit)*300.,
              grab(self.peak)*12.,(grab(self.peak)-st)*32.,m.rest[ix]-1.,
              grab(self.support),grab(self.signal),grab(self.loss),
              u+w,(u-w).abs(),(su+sw)*3.,(su-sw).abs()*5.,
              self.fixed[ix].float(),self.interior[ix].float(),
              torch.full_like(st,self.w.step/160.),(self.w.hit<=self.w.step).float()[:,None].expand_as(st))
        context=torch.cat((torch.stack(info,2),self.basis[ix],self.centroid[ix]*.5,self.rate[B,ix]),2)
        return ix,grab(eligible),context.clamp(-8.,8.),h

    def response(self,properties,history):
        k,c,v=super().response(properties,history)
        now=self.w.step
        if now<BEGIN:
            return k,c,v
        ix,valid,x,h=self.select(k,c,v,history)
        if self.collect:
            self.traces.append((ix,valid,x.half(),h.half()))
        if self.model is not None:
            shift,logit,aux=self.model(x,h)
            gain,limit,from_step=self.option
            if now>=from_step:
                prev=c.gather(1,ix)
                limit=limit*prev
                adjust=(gain*shift).clamp(-limit,limit)*valid
                new=prev-adjust
                strain=h[:,:,-1,0]*.125
                self.changes.append(torch.stack((((strain>prev)&(strain<=new)&valid).sum(1),
                                                ((strain<=prev)&(strain>new)&valid).sum(1)),1))
                c=c.scatter(1,ix,new)
        return k,c,v


def run(m,p,z,base,controller,params,key,model=None,option=None,collect=False,record=True):
    w,events=setup(m,p,z,base,key)
    trace=Clock(m,w,controller,z,params,record).configure(z).attach(model,option,collect)
    try:
        y=finish(w,events)
        if record:
            assert len(trace.steps)==160
            f,l=zip(*trace.steps)
            y.update(pair=torch.stack(f,1),loss=torch.stack(l,1))
        budget=torch.stack(trace.log,1)
        assert (budget[...,0]-budget[...,1]).max()<=1.e-4
        y["budget"]=budget
        if collect:
            assert len(trace.traces)==160-BEGIN
            y["traces"]=trace.traces
        if trace.changes:
            y["changes"]=torch.stack(trace.changes,1).sum(1)
        return y
    finally:
        w.net,w.m=trace.inner,trace.base
        trace.w=None


def supervised(traces,first):
    ix,active,x,h=[torch.stack(z,1) for z in zip(*traces)]
    b,t,e=ix.shape
    a=first.gather(1,ix.flatten(1)).reshape(b,t,e)
    step=torch.arange(BEGIN+1,161,device=first.device)[None,:,None]
    delta=a-step
    actual=(a>0)&(a<=160)
    target=torch.stack((actual&(delta<=0),actual&(delta<=-4),actual&(delta<=4),
                        actual&(delta.abs()<=4),actual&(delta>0)&(delta<=8),a==0),3)
    return {k:v.flatten(0,1) for k,v in dict(context=x,history=h,target=target,live=active).items()}
