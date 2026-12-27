"""A laboratory-style, low-amplitude three-load assay with a fresh start for each axis."""
import torch
from matter16 import Interior,frame_basis,lab,specimen
from volume13 import expand
from rig13 import Rig,ImageSet,raster,WIDTH

PULSE=(20,44,68,96)
MAG=.088


def probe_state(m,public):
    state=expand(public,3)
    basis=frame_basis(m,state["x"])
    # Compression plus a smaller transverse component. Only boundary locations are actuated.
    q=m.ref[:m.bound]
    speed=torch.zeros((3,m.n,3),device=m.device)
    for j in range(3):
        boundary=q[:,j].abs()==q[:,j].abs().max()
        side=-q[:,j].sign()*boundary.float()
        speed[j,:m.bound,j]=side*MAG
        speed[j,:m.bound,(j+1)%3]=side*q[:,(j+2)%3]*MAG*.29
    state["v"]=lab(speed.repeat(len(public["x"]),1,1),basis)
    return state


@torch.no_grad()
def assay(geom,public,net,field=None,gap=None):
    m=geom.m
    reference=net is None
    if reference!=(field is not None and gap is not None):
        raise ValueError("A nominal probe cannot consume hidden parameters")
    state=probe_state(m,public)
    n=len(state["x"])
    mixture=field.repeat_interleave(3,0) if reference else torch.full((n,36),.5,device=m.device)
    missing=gap.repeat_interleave(3,0) if reference else torch.zeros(n,227,device=m.device,dtype=torch.bool)
    w=geom.chamber(state,net,mixture,missing)
    w.advance(96)
    if w.fault.any() or w.res.max()>2.e-5 or w.impulse.any() or ((w.first>0)&(w.first<=96)).any():
        raise RuntimeError(("Probe changed topology or made contact",int(((w.first>0)&(w.first<=96)).sum()),
                            float(w.impulse.max()),float(w.res.max())))
    return [w.frames[t][0] for t in PULSE],w.res


def expose(rig,x,step,seed,stress=False):
    # Independent precision acquisition. Siblings share the sensor perturbation, not the response.
    n=len(x)
    assert n%6==0
    g=torch.Generator(device=x.device).manual_seed(seed)
    def paired(shape,normal=False):
        fn=torch.randn if normal else torch.rand
        a=fn((n//6,3,*shape),device=x.device,generator=g)
        return a[:,None].expand(-1,2,-1,*shape).reshape(n,*shape)
    jitter=paired((rig.mesh.n,3),True)*(.0019 if stress else .00060)
    im=raster(rig,x+jitter,step)
    # Partial loss of image strips independent of deformation. Z-buffer occlusion remains.
    centre=paired((3,1,1))*WIDTH
    hidden=(rig.range[None,None,None,:]-centre).abs()<(16 if stress else 3)
    return ImageSet(step,im.rgb.masked_fill(hidden[...,None],0),im.z.masked_fill(hidden,0))


def residual(rig,nominal,im):
    # No ground-truth windows or renderer IDs. Differences remove deterministic window bias.
    ideal=raster(rig,nominal,im.step)
    vec,weight,flux,_=rig.read(nominal,im)
    ref,base,reference,_=rig.read(nominal,ideal)
    delta=vec-ref
    valid=(weight>0)&(base>0)&((flux-reference).abs()<.55)&(delta.norm(dim=-1)<.04)
    conf=(base*weight*valid).clamp(0.,1.)
    fused=(delta*conf[...,None]).sum(1)/conf.sum(1).clamp_min(.2)[...,None]
    return fused[:,:114],(conf[:,:,:114].sum(1)/3.)


class Reader:
    """Input is B instances times three loads, each containing three RGB-D cameras per time."""
    def __init__(self,geom,rig,public,nominal_net):
        if nominal_net is None:
            raise ValueError("Need a learned nominal forward model")
        self.rig=rig
        self.batch=len(public["x"])
        self.basis=frame_basis(geom.m,public["x"])
        self.prior,self.balance=assay(geom,public,nominal_net)
        self.tape=[]

    def frame(self,packet):
        j=len(self.tape)
        if j>=len(PULSE) or packet.step!=PULSE[j]:
            raise ValueError("Only the next assay frame is legal")
        packet.check(self.batch*3,self.rig.device)
        delta,quality=residual(self.rig,self.prior[j],packet)
        direction=specimen(delta.view(self.batch,3,114,3),self.basis)
        self.tape.append(torch.cat((direction,quality.reshape(self.batch,3,114,1)),3))

    def finish(self):
        if len(self.tape)!=4:
            raise ValueError("Four measurement times required. For absent observations use zero pixels")
        return torch.stack(self.tape,2).permute(0,3,1,2,4).contiguous()


def sensor_seed(group,start):
    groups=("fit","dev","cal","main","miss","stress","demo")
    return 3_160_000_000+groups.index(group)*100000+start*10


def pictures16(geom,rig,d,group,start):
    truth,res=assay(geom,d["prior"],None,d["material"],d["gap"])
    frames=[]
    for j,(x,t) in enumerate(zip(truth,PULSE)):
        f=expose(rig,x,t,sensor_seed(group,start)+j,group=="stress")
        if group=="miss":
            f=ImageSet(t,torch.zeros_like(f.rgb),torch.zeros_like(f.z))
        frames.append(f)
    return frames,res


def observe16(geom,rig,prior,model,frames):
    stream=Reader(geom,rig,prior,model)
    for a in frames:
        stream.frame(a)
    return stream.finish()
