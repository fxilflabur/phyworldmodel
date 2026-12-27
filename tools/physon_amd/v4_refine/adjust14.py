"""Bounded post-observation controls around the unchanged, trained Transformer modules."""
import torch
from memory11 import Autonomous
from revision8 import RevisedWorld
from observer13 import fixed
from rig13 import ImageSet
from restore12 import rollout12

# Odds threshold, load exponent, response blend. Preserve the original measured uncertainty.
FORCE=tuple((bias,gain,.6) for gain in (2.,3.,4.,6.) for bias in (.35,.65,1.,1.4))+(
       (.10,2.,.38),(.20,3.,.38),(.35,5.,.38),(.60,7.,.38))
SENSOR=tuple((tol,gain) for tol in (.0045,.0065,.010) for gain in (.25,.5,.7,.85,1.))
# Fixed-gain contribution in flight and after engagement, then remaining relative
# displacement and velocity fractions. All settings still use learned motion tokens.
CONTACT=tuple((pre,post,a,b) for pre,post in ((0.,.0),(.3,.6),(.6,.6),(.5,.85))
              for a,b in ((0.,.25),(.25,.50),(.5,.75),(.75,1.),(1.,1.)))
POST=tuple((temp,w) for temp in (1.,2.,4.,8.,12.,16.) for w in (.0,.25,.5,.75,.9))


class LoadAware(Autonomous):
    def __init__(self,m,base,entry,view,net,settings):
        self.bias,self.power,self.mix=settings
        super().__init__(m,base,entry,view,net,(0.,1.,.12,0.))

    def update(self,strain):
        super().update(strain)
        old=RevisedWorld.attenuation(self)
        p=self.effective.clamp(.0001,.99)
        # The denominator is derived from the estimated material scale, not from the reference.
        magnitude=(strain.abs()*self.posterior[...,0]/.11).clamp(.05,4.)
        score=p.log()-(1.-p).log()+self.power*magnitude.log()-self.bias
        new=.99*(score/.22).sigmoid()
        lower=torch.where(self.q>=.75,.8*old,0.)
        self.effective=torch.maximum(torch.lerp(old,new,self.mix),lower)
        self.updates[-1][:,1]=(self.effective*(self.first>256)).sum(1)


@torch.no_grad()
def forecast11(m,base,entry,view,seq,net,settings):
    if tuple(a.frame for a in seq)!=(36,40,44,48):
        raise ValueError("Use only the four legal sensor times")
    w=LoadAware(m,base,entry,view,net,settings)
    for p in seq:
        w.advance(p.frame)
        w.observe(p)
    w.advance(64)
    y=w.output()
    y["dynamic"]=torch.stack(w.updates,1)
    return y


class MotionScale:
    def __init__(self,observer,gain):
        self.source=observer
        self.gain=gain

    def motion(self,m,a):
        dx,dv,h=self.source.motion(m,a)
        return dx,dv*self.gain,h

    def material(self,*args):
        return self.source.material(*args)


def forecast12(m,base,entry,view,images,net,settings):
    tolerance,gain=settings
    revised=(MotionScale(entry[0],gain),*entry[1:])
    return rollout12(m,base,revised,view,images,net,"V","gate",tolerance)


class Engagement:
    """Scale relative motion in contact. The common correction uses the actual 150:36 mass ratio."""
    def __init__(self,observer,config):
        self.source=observer
        self.pre,self.post,self.keep_x,self.keep_v=config

    def __call__(self,tape):
        delta,weights=self.source(tape)
        tokens=tape[:,-1]
        control,unused=fixed(tokens,.60,.25)
        hit=tokens[:,0,0,15].bool()
        weight=torch.where(hit,self.post,self.pre)
        update=torch.lerp(delta[:,-1],control,weight[:,None,None])
        mean=(150.*update[:,0]+36.*update[:,1])/186.
        dx,dv=(update-mean[:,None]).split(3,-1)
        projected=mean[:,None]+torch.cat((dx*self.keep_x,dv*self.keep_v),-1)
        valid=tokens[...,3].sum(2)>0
        apply=hit&valid.all(1)
        result=torch.where(apply[:,None,None],projected,update)
        return torch.cat((delta[:,:-1],result[:,None]),1),weights


def interrupted(packets):
    seq=[]
    for j,p in enumerate(packets):
        rgb=p.rgb.clone()
        depth=p.z.clone()
        rgb[:,j%3]=0
        depth[:,j%3]=0
        seq.append(ImageSet(p.step,rgb,depth))
    return seq


def pool(logits,settings):
    temp,w=settings
    p=(logits["learned"]/temp).softmax(-1)
    q=(logits["explicit"]/.25).softmax(-1)
    return torch.lerp(p,q,w)
