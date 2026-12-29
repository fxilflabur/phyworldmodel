"""Live observer using the FT19R initial field. No physical references or paired cases."""
import torch
from common import solid
from volume13 import DATES
from local15 import LocalBasis,context,zero_center
from monitor18 import configuration,features
from matter16 import lab
from events21 import Detector,available


class Observer:
    def __init__(self,app,m,rig,public,estimate,model,threshold,decoder="point"):
        if m.shape!=(6,5,5) or m.cut or decoder not in ("point","absolute"):
            raise ValueError("Wrong observer domain or decoding mode")
        self.m=m
        self.local=LocalBasis(rig,public)
        self.material=configuration(m,public,estimate)
        self.model=Detector(model,threshold)
        self.point=app.primary.parent.model(15)
        self.scale=app.policy["alarm"]["gain"]
        new=lambda:m.world(public,solid(app),estimate["material"],estimate["absent"])
        self.dry,self.world=new(),new()
        self.active=torch.zeros(len(self.world.x),device=m.device,dtype=torch.bool)
        self.records=[]
        self.audit=[]
        self.done=False
        self.mode=decoder

    @torch.no_grad()
    def push(self,image):
        j=len(self.audit)
        if self.done or j>=len(DATES) or image.step!=DATES[j]:
            raise ValueError("Unexpected camera time")
        m,w=self.m,self.world
        image.check(len(w.x),m.device)
        t=image.step
        prev=DATES[j-1] if j else 0
        self.dry.advance(t)
        z=features(self.local.inspect(self.dry,image,prev,self.material))
        hit,prob,proposal=self.model.push(t,z)
        valid=available(z)
        self.active=self.active|hit
        use=self.active&valid
        w.advance(t)
        if self.mode=="point":
            obs=self.local.inspect(w,image,prev,self.material)
            self.records.append(obs)
            a,b=context(self.records)
            rx,rv=self.point(a,b,w.live).split(3,-1)
            dx=lab(zero_center(m,(rx*self.scale[0]).clamp(-.12,.12)),self.local.axes)
            dv=lab(zero_center(m,(rv*self.scale[1]).clamp(-.5,.5)),self.local.axes)
        else:
            rx,rv=proposal.split(3,-1)
            dx=torch.zeros_like(w.x)
            dv=torch.zeros_like(w.v)
            target=lambda a,b,c:(lab(a,self.local.axes)+b[:,:m.bound]-c[:,:m.bound])
            dx[:,:m.bound]=target(rx,self.dry.x,w.x).clamp(-.12,.12)*.80
            dv[:,:m.bound]=target(rv,self.dry.v,w.v).clamp(-.50,.50)*.68
            dx,dv=zero_center(m,dx),zero_center(m,dv)
        mask=use[:,None,None]&~m.right[None,:,None]
        w.assimilate(dx*mask,dv*mask)
        self.audit.append(torch.stack((hit.float(),prob,valid.float(),use.float()),1))
        return self.audit[-1].clone()

    @torch.no_grad()
    def finish(self):
        if self.done or len(self.audit)!=len(DATES):
            raise ValueError("Commit all exposure slots exactly once, including empty packets")
        self.done=True
        forecast=self.world.finish()
        dry=self.dry.finish()
        return forecast,dry,torch.stack(self.audit,1),torch.stack(self.model.rows,1)


class VolumeView:
    def __init__(self,m):
        self.core=m.core
        self.chamber=m.world


@torch.no_grad()
def previous(app,m,rig,p,est,images):
    u=app.primary
    stream=app.final.TerminalStream(VolumeView(m),rig,solid(app),p,est,u.parent.model(15),
                                   u.model("A"),app.policy["alarm"],app.model("A"),app.policy["terminal"])
    for im in images:
        stream.frame(im)
    y=stream.finish()
    states=y["monitor"][...,0].bool()
    # A persistent on-state is a single decision, even across a missing exposure.
    first=states&(states.cumsum(1)==1)
    return y,first
