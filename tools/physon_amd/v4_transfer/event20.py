"""Substep risk refresh using four past samples with exactly the trained temporal spacing."""
import torch
from actions19 import setup,finish
from mechanics20 import Meter,nearest


class Timely(Meter):
    def response(self,properties,history):
        k,c,v=self.inner.response(properties,history)
        step=self.w.step
        st=history[:,:,-1,0]*.125
        self.peak=torch.maximum(self.peak,st)
        quota,price,exponent,interval,shift,wait=self.policy
        if step==0:
            self.ring=[]
        if step>=72 and step%interval==0:
            z=self.tokens(k,c,v,history)
            self.ring.append(z)
            stride=8//interval
            if len(self.ring)>3*stride+1:
                self.ring.pop(0)
            if step>=96:
                tape=torch.stack(self.ring[::stride],2)
                assert tape.size(2)==4
                near,mask=nearest(self.base,self.lookup,z,self.w.live,self.link)
                r=self.predictor(tape,near,mask).sigmoid()
                self.risk20=r
        if step>=96:
            r=self.risk20
            p=torch.lerp(r[...,0],r[...,1],min(1.,(shift+step%interval)/4.))
            p=p.clamp(.00001,.99999)
            active=self.w.live&self.region
            level=(k*st+v*history[:,:,-1,1]/.8).abs()
            cost=(1.-p).clamp_min(.05)*active
            # A bounded offer per specimen, with optional rejection of the whole update.
            value=(p*level/(1.-p).clamp_min(.05)).masked_fill(~active,0.)
            top=value.amax(1,keepdim=True)
            priorities=(value/top.clamp_min(.001))**exponent
            quality=(top/(price+.0001)).clamp(0.,5.).pow(6)
            allowed=self.fail_budget[:,None]*quota*quality/(1.+quality)
            self.loss=(priorities*allowed/(cost*priorities).sum(1,keepdim=True).clamp_min(1.e-6)).clamp_max(.97)
            self.log.append(torch.cat(((self.loss*cost).sum(1,keepdim=True),allowed),1))
            if wait:
                # Increase the threshold only when the current candidate cut is unlikely to be real.
                c=c*(1.+wait*(.45-r[...,1]).clamp_min(0.)*self.region)
        return k*(1.-self.loss),c,v*(1.-self.loss)


def timely(m,p,est,net,key,predictor,settings):
    w,actions=setup(m,p,est,net,key)
    meter=Timely(m,w,predictor,est,settings,True)
    try:
        y=finish(w,actions)
        assert len(meter.steps)==160
        force,loss=zip(*meter.steps)
        spent=torch.stack(meter.log,1)
        assert (spent[...,0]-spent[...,1]).max()<=1.e-4
        y.update(pair=torch.stack(force,1),loss=torch.stack(loss,1),budget=spent)
        return y
    finally:
        w.net,w.m=meter.inner,meter.base
        meter.w=None
