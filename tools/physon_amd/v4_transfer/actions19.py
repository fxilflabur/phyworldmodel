"""Independent public controls. The frozen interior is the only object-specific material input."""
import torch
from matter16 import lab,specimen

ACTIONS=("strike","side","twist","cycle","notch")


def control(m,p,key):
    if key not in ACTIONS or (key=="notch")!=m.cut:
        raise ValueError("Use the matching post-machining geometry")
    axes=m.axes(p)
    x,v=p["x"].clone(),p["v"].clone()
    local=specimen(x,axes)
    u=specimen(v,axes)
    # Reposition the same incoming striker on the transverse side in target coordinates.
    if key=="side":
        shift=local[:,m.bound:].mean(1)
        gap=shift[:,0]-(m.shape[0]-1)*.5-2.
        new=torch.stack((shift[:,1],(m.shape[1]-1)*.5+2.5+gap,shift[:,2]),1)
        x[:,m.bound:]=lab(m.ref[m.bound:][None]+new[:,None],axes)
        v[:,m.bound:]=lab(u[:,m.bound:][...,[1,0,2]],axes)
    scheduled={}
    if key in ("twist","cycle"):
        # Known actuator velocity jumps on end faces. Separate the free projectile.
        z=m.ref[:m.bound]
        s=z[:,0]
        edge=(s.abs()==s.abs().max()).float()*s.sign()
        v[:,m.bound:]=lab(torch.cat((u[:,m.bound:,:1].abs(),u[:,m.bound:,1:]),2),axes)
        increment=torch.zeros_like(v)
        drive=u[:,m.bound,0].abs()/2.1
        if key=="twist":
            a=torch.stack((0.*edge,-edge*z[:,2],edge*z[:,1]),1)*.44
            events=((20,-1.2),(56,-.8))
        else:
            a=torch.stack((edge,.13*edge*z[:,2],.0*edge),1)*.76
            events=((20,-1.65),(44,1.45),(68,-1.45),(96,1.15))
        increment[:,:m.bound]=lab(a[None]*drive[:,None,None],axes)
        v=v+increment
        scheduled={k:r*increment for k,r in events}
    return dict(p,x=x,v=v),scheduled


def setup(m,p,estimate,net,key):
    initial,actions=control(m,p,key)
    w=m.world(initial,net,estimate["material"],estimate["absent"])
    return w,actions


def finish(w,actions):
    for step,dv in actions.items():
        w.advance(step)
        w.assimilate(torch.zeros_like(w.v),dv)
    return w.finish()


def action(m,p,estimate,net,key):
    return finish(*setup(m,p,estimate,net,key))


def mount(m,cut,p,estimate,key):
    if key=="notch":
        q,z=cut.transplant(m,p,estimate)
        return cut,q,z
    return m,p,estimate
