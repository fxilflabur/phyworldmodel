"""Per-substep projected allocation with an explicit minimum benefit and cumulative price."""
import torch
from mechanics20 import Meter
from actions19 import setup,finish


class Guarded(Meter):
    def response(self,properties,history):
        key,crit,vis=self.inner.response(properties,history)
        step=self.w.step
        st=history[:,:,-1,0]*.125
        self.peak=torch.maximum(self.peak,st)
        if step%8==0:
            self.update(key,crit,vis,history)
        fraction,price,sharp,credit,limit,offset=self.policy
        if step>=96:
            first,mid,end,gap=self.rate.unbind(-1)
            j=max(0.,min(8.,step%8+offset))
            p=torch.lerp(first,mid,j/4.) if j<4. else torch.lerp(mid,end,(j-4.)/4.)
            p=p.clamp(1.e-5,1.-1.e-5)
            active=self.w.live&self.region
            force=(key*st+vis*history[:,:,-1,1]/.8).abs()
            cost=(1.-p).clamp_min(.05)*active
            value=(p*force/(1.-p).clamp_min(.05)).masked_fill(~active,0.)
            top=value.amax(1,keepdim=True)
            score=(value/top.clamp_min(.001))**sharp
            # Skip a noisy interval if no active edge has high expected force per support loss.
            useful=(top/(price+1.e-6)).clamp(0.,2.).pow(5)
            demand=useful/(1.+useful)
            if step==96:
                self.credit=0.
                self.total=0.
            income=fraction*self.fail_budget[:,None]
            room=income+self.credit
            offer=torch.minimum(room,limit*income)*demand
            self.loss=(score*(offer/(score*cost).sum(1,keepdim=True).clamp_min(1.e-6))).clamp_max(.97)
            used=(cost*self.loss).sum(1,keepdim=True)
            self.credit=(room-used).clamp_min(0.)*credit
            self.total=self.total+used
            self.log.append(torch.cat((self.total,income*(step-95)),1))
        return key*(1.-self.loss),crit,vis*(1.-self.loss)


def protect(m,p,est,net,key,predictor,settings):
    w,actions=setup(m,p,est,net,key)
    meter=Guarded(m,w,predictor,est,settings,True)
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
