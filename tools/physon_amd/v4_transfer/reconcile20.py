"""Use one additional diagnostic of the original probe, frozen before all action branches."""
import torch
from actions19 import setup,finish
from mechanics20 import Meter


class Reconciled(Meter):
    def configure(self,z):
        self.signal=self.support.new_zeros(self.support.shape)
        self.signal[:,self.base.edges]=z["uncertain"]
        self.revised=((1.-self.signal)*(~self.w.live)*self.region).sum(1)
        self.cost_cap=.75*self.revised+.25*self.fail_budget
        return self

    def response(self,properties,history):
        k,c,v=self.inner.response(properties,history)
        step=self.w.step
        st=history[:,:,-1,0]*.125
        self.peak=torch.maximum(self.peak,st)
        if step%8==0:
            self.update(k,c,v,history)
        fraction,price,power,scale,from_step=self.policy
        if step>=from_step:
            now,mid,end,missing=self.rate.unbind(-1)
            j=step%8
            r=torch.lerp(now,mid,j*.25) if j<4 else torch.lerp(mid,end,(j-4.)*.25)
            conditional=((r-missing)/(1.-missing).clamp_min(.001)).clamp(0.,1.)
            # Keep the geometry and original commits. Re-weight only live connections.
            combined=self.signal+(1.-self.signal)*conditional
            prob=torch.where(self.fixed,torch.lerp(r,combined,scale),r).clamp(1.e-5,.99999)
            alive=self.w.live&self.region
            cost=(1.-prob).clamp_min(.04)*alive
            force=(k*st+v*history[:,:,-1,1]/.8).abs()
            value=(prob*force/(1.-prob).clamp_min(.04)).masked_fill(~alive,0.)
            top=value.amax(1,keepdim=True)
            priority=(value/top.clamp_min(.001))**power
            demand=(top/price).clamp_max(4.).pow(6.)
            allowed=self.cost_cap[:,None]*fraction*demand/(1.+demand)
            self.loss=(priority*allowed/(priority*cost).sum(1,keepdim=True).clamp_min(1.e-6)).clamp_max(.97)
            self.log.append(torch.cat(((self.loss*cost).sum(1,keepdim=True),allowed),1))
        return k*(1.-self.loss),c,v*(1.-self.loss)


def reconcile(m,p,est,net,key,predictor,settings):
    w,actions=setup(m,p,est,net,key)
    meter=Reconciled(m,w,predictor,est,settings,True).configure(est)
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
