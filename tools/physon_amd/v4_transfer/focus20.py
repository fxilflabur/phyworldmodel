"""Force-aware allocation for 3D, using sharp priorities under a specimen-specific soft cost."""
import torch
from mechanics20 import Meter
from actions19 import setup,finish


class Focus(Meter):
    def response(self,properties,history):
        key,crit,vis=self.inner.response(properties,history)
        step=self.w.step
        st=history[:,:,-1,0]*.125
        self.peak=torch.maximum(self.peak,st)
        if step%8==0:
            self.update(key,crit,vis,history)
        fraction,power,sharp,delay,risk_floor,guard=self.policy
        if step>=delay and step%2==0:
            # Only current sensor-independent stresses and the latest predicted probabilities.
            first,mid,end,gap=self.rate.unbind(-1)
            j=step%8
            p=torch.lerp(first,mid,(j+.5)/4.) if j<4 else torch.lerp(mid,end,(j-3.5)/4.)
            p=p.clamp(1.e-5,1.-1.e-5)
            live=self.w.live&self.region
            level=(key*st+vis*history[:,:,-1,1]/.8).abs().clamp(.005,10.)
            # A floor on estimated cost protects against overconfident misclassifications.
            cost=(1.-p).clamp_min(.15)*live
            value=(p.logit()+power*level.log())
            selected=value.masked_fill(~live,-1.e4)
            scale=selected.amax(1,keepdim=True)
            weights=((selected-scale)*sharp).exp()*live
            available=self.fail_budget[:,None]*fraction
            demand=(selected.exp().clamp_max(10.)*weights).sum(1,keepdim=True)/weights.sum(1,keepdim=True).clamp_min(.001)
            allowed=available*demand/(demand+risk_floor)
            loss=(weights*(allowed/(weights*cost).sum(1,keepdim=True).clamp_min(1.e-6))).clamp_max(.97)
            spent=(cost*loss).sum(1)
            self.log.append(torch.stack((spent,allowed[:,0]),1))
            self.loss=loss
        # A soft force multiplier applies to the complete elastic and viscous pair.
        if guard:
            crit=crit*(1.+guard*(.5-self.rate[...,2])*self.region)
        return key*(1.-self.loss),crit,vis*(1.-self.loss)


def focus(m,p,est,net,key,predictor,settings):
    w,actions=setup(m,p,est,net,key)
    meter=Focus(m,w,predictor,est,settings,True)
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
