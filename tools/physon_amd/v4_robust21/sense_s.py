"""New acquisitions and random image-plane shifts for the sensor stress study."""
import numpy as np,torch
from parent_s import solid,estimate
from scenes import population,PANELS,probe,image_seed,expose,PULSE
from motion_data import reference,cameras,repeats
from stream21 import previous_stream,latest
from guard_s import align
from volume13 import DATES

MODES=("pilot","calibrate","dev","train","verify","example")
CONDITIONS=("base","noise","glitch","random","occluded","ood","blank")


def capture(app,stage,condition,start,n):
    label="base" if condition=="random" else condition
    i=8 if stage=="train" else MODES.index(stage)
    key=[2026122925,i,CONDITIONS.index(condition),PANELS.index(label)]
    m,rig,_=app.primary.domain((6,5,5))
    p,d=population(m,key,start,n)
    assay,_=probe(m,p,truth=d)
    survey=[expose(rig,assay[:,j].contiguous(),t,image_seed(key,start,912+j),condition in ("noise","ood")) for j,t in enumerate(PULSE)]
    times,ref=reference(m,p,d,key,start,label)
    frames=cameras(rig,ref,key,start,label)
    changed=torch.zeros(n*8,8,3,device=m.device,dtype=torch.bool)
    if condition=="glitch":
        changed[:,2]=frames[2].z.flatten(2).gt(0).any(2)
    if condition=="random":
        rng=np.random.default_rng([*key,start,883])
        shifts=np.zeros((n,8,3,2),np.int64)
        for b in range(n):
            t=int(rng.integers(0,8))
            a=int(rng.integers(2))
            seen=np.flatnonzero(frames[t].z[b*8].flatten(1).gt(0).any(1).cpu().numpy())
            cameras_hit=rng.choice(seen,size=int(rng.integers(1,len(seen)+1)),replace=False)
            shifts[b,t,cameras_hit,a]=rng.choice([-3,-2,2,3])
        texture=torch.as_tensor(shifts,device=m.device).repeat_interleave(8,0)
        changed=texture.ne(0).any(-1)
        frames=[align(f,-texture[:,j]) for j,f in enumerate(frames)]
    return (m,rig,p,survey,frames),times,ref,changed


def init(app,visible):
    m,rig,p,survey,images=visible
    _,z=estimate(app,m,rig,p,survey)
    return repeats(p,4),repeats(z,4)


def make_record(app,stage,condition,start,n):
    from matter16 import specimen
    visible,times,truth,_=capture(app,stage,condition,start,n)
    p,z=init(app,visible)
    m,rig,_,_,frames=visible
    stream=previous_stream(app,m,rig,p,z)
    signals=[]
    for im in frames:
        stream.frame(im)
        signals.append(latest(stream))
    prediction=stream.finish()
    idx=times.new_tensor(DATES)//4
    motion=[]
    for k in ("x","v"):
        error=(truth[k]-prediction[k])[:,idx,:m.bound]
        motion.append(specimen(error-error.mean(2,keepdim=True),m.axes(p)))
    done=(times[:,None]<times.new_tensor(DATES)[None,:,None]).sum(2)>1
    new=done&~torch.cat((torch.zeros_like(done[:,:1]),done[:,:-1]),1)
    recent=new|torch.cat((torch.zeros_like(new[:,:1]),new[:,:-1]),1)
    return dict(signal=torch.stack(signals,1).half(),target=torch.cat(motion,3).half(),times=times,
                labels=torch.stack((new,recent,done),2).float())
