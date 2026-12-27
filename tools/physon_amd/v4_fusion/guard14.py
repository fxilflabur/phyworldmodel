"""Mechanism checks on disjoint development configurations. Independent of test generation."""
import torch
from gate32 import R,digest,read
from base14 import strict,solid,Mesh3,build,prior2,packets,prior_view,advance,POLICY,elapsed,timed
from audit14 import Gain,learned
from scenes13 import generate3
from volume13 import Chamber,DATES,hypotheses,expand,masks
from rig13 import ImageSet,Rig,raster,take_images
from observer13 import predict,Stream3
from belief14 import bank,pick
from memory11 import propagate
from restore12 import rollout12
from cache14 import captured,jpeg
from camera9 import CameraFrame
from metrics14 import cost,score11,score12,score13,score14
from trial8r import networks
from optical9 import simulate


def blank(p):
    return ImageSet(p.step,torch.zeros_like(p.rgb),torch.zeros_like(p.z))


def trial11(seed,settings):
    m,base,methods=build(seed)
    net=learned(11,seed)
    d=prior2("dev")
    view=prior_view(d)
    seq=packets(m,d,True)
    a=methods["HR"]
    original=advance(m,base,a,view,seq,POLICY,True)
    control=propagate(m,base,a,view,seq,store=torch.zeros(64,1,device="cuda",dtype=torch.long))
    assert all(torch.equal(original[k],control[k]) for k in ("x","v","first","work"))
    logs={}
    for label in ("rule","current","learn"):
        y,t=elapsed(lambda:propagate(m,base,a,view,seq,net,settings["memory"],rule=label=="rule",static=label=="current"))
        assert torch.equal(y["x"][:,:17],original["x"][:,:17]) and torch.equal(y["v"][:,:17],original["v"][:,:17])
        assert not torch.equal(y["x"][:,-1],original["x"][:,-1])
        assert y["dynamic"].shape==(64,8,4)
        if label!="rule":
            assert y["dynamic"][...,2:].abs().sum()>0
        assert y["work"][:,-2:].abs().max()<2.e-6
        logs[label]=dict(timing=t,**cost(*score11(y,d)),updates=y["dynamic"].mean((0,1)).tolist())
    return dict(work_units=320,stats=logs,prefix_equal=True,parity=True,energy=True)


def trial12(seed,settings):
    m,base,paths=build(seed)
    d=prior2("dev")
    view=prior_view(d)
    frames,ok=captured(d["x"],2026131211)
    jpeg_frames,size,h=jpeg(frames,65)
    entry=paths["HR"]
    prior=networks(seed)
    logs={}
    altered=[CameraFrame(v.frame,v.rgb,torch.zeros_like(v.depth)) for v in jpeg_frames]
    for mode in ("V","VD"):
        net=learned(12,seed,mode)
        for key in ("before","gate"):
            call=lambda:simulate(m,base,entry,view,jpeg_frames,prior[mode],mode)
            if key=="gate":
                call=lambda:rollout12(m,base,entry,view,jpeg_frames,net,mode,"gate",settings[mode])
            y,t=elapsed(call)
            logs[mode+key]=dict(timing=t,**cost(*score12(y,d,ok,mode)))
        if mode=="V":
            q=rollout12(m,base,entry,view,altered,net,mode,"gate",settings[mode])
            assert torch.equal(q["x"],y["x"]) and torch.equal(q["first"],y["first"])
        else:
            late=[*jpeg_frames[:3],*[CameraFrame(z.frame,torch.full_like(z.rgb,12),torch.zeros_like(z.depth))
                                          for z in jpeg_frames[3:]]]
            q=rollout12(m,base,entry,view,late,net,mode,"gate",settings[mode])
            assert torch.equal(q["x"][:,:12],y["x"][:,:12]) and not torch.equal(q["x"][:,-1],y["x"][:,-1])
            assert all(not a.seen.any() for a in q["measurements"][2:])
    return dict(work_units=384,stats=logs,no_depth_leak=True,causal=True,jpeg=h,bytes=size)


def trial13(seed,settings):
    m=Mesh3("cuda")
    rig=Rig(m)
    d=generate3(m,13,"dev",0,64)
    net=solid(seed)
    sensor=Gain(learned(13,seed),settings["velocity"])
    public=d["public"]
    ref=d["truth"]
    frames=take_images(rig,ref,13,"dev",0)
    nothing=[blank(x) for x in frames]
    def sim(mode,sequence):
        return predict(rig,net,sensor,public,sequence,mode)
    logged=sim("log",frames)
    a=sim("open",[])
    quiet=sim("multi",nothing)
    for k in ("x","v","first","impulse","hit","contact"):
        assert torch.equal(a[k],quiet[k]) and torch.equal(logged[k],a[k]),k
    first_sensor=Stream3(rig,net,sensor,public)
    first_sensor.frame(frames[0])
    try:
        first_sensor.frame(frames[0])
        raise AssertionError("duplicate")
    except ValueError:
        pass
    assert first_sensor.last==8
    w=first_sensor.world
    prior=Chamber(m,public,net)
    prior.advance(9)
    w.advance(9)
    states=float((w.x-prior.x).abs().max())
    assert states>0
    q=sim("multi",[*frames[:5],*nothing[5:]])
    logs={}
    for label in ("single","early","fixed","multi"):
        y,t=elapsed(lambda:predict(rig,net,sensor,public,frames,label,alpha=settings["fixed"][0],beta=settings["fixed"][1]))
        logs[label]=dict(timing=t,**cost(*score13(y,ref)))
    assert torch.equal(q["x"][:,:17],y["x"][:,:17]) and torch.equal(q["first"].clamp_max(64),y["first"].clamp_max(64))
    assert not torch.equal(q["x"][:,-1],y["x"][:,-1])
    assert (y["jumps"][:,:,2].abs().sum(1)>0).all()
    impulse=int((a["impulse"]!=y["impulse"]).sum())
    event=int((a["first"]!=y["first"]).any(1).sum())
    contact=int((a["hit"]!=y["hit"]).sum())
    assert min(impulse,event,contact)>0
    return dict(work_units=512,stats=logs,duplicate_blocked=True,blank_exact=True,log_exact=True,
                causal=True,step9=states,different_impulse=impulse,different_first=event,different_hit=contact)

def trial14(seed,settings):
    m=Mesh3("cuda")
    rig=Rig(m)
    d=generate3(m,14,"dev",0,16)
    public=d["public"]
    labels=torch.arange(4,device=m.device).repeat(16)
    net=solid(seed)
    belief=learned(14,seed)
    scene=d["truth"]
    frames=take_images(rig,scene,14,"dev",0)
    assert (public["mass"]==1.18).all()
    inside,_,gap=masks(m)
    assert inside.sum()==36 and gap.sum()==49 and (public["shell"][:,inside]==-1).all()
    for k in ("rgb","z"):
        a=getattr(frames[0],k).unflatten(0,(-1,4))
        assert (a==a[:,:1]).all()
    initial=hypotheses(m,public)
    assert (initial["absent"].sum(1)==(labels%2)*49).all()
    assert (initial["category"][:,inside]==labels[:,None]//2).all()
    (w,score),timing=timed(lambda:bank(rig,net,public,frames,belief,settings["learned"]),64)
    x=score["tokens"]
    original=belief(x)
    perm=torch.tensor([2,0,3,1],device=m.device)
    gap=float((belief(x[:,:,perm])-original[:,:,perm]).abs().max())
    assert gap<.00015
    changed=x.clone()
    changed[:,5:]*=-1.
    assert torch.equal(original[:,:5],belief(changed)[:,:5])
    assert torch.allclose(score["learned"][:,-1],original[:,-1]/settings["learned"],atol=1.e-5)
    prob=score["learned"].softmax(-1)
    assert (prob[:,0]-.25).abs().max()<.0001
    assert (prob[:,-1]-.25).abs().max()>.01
    # Repeated identical appearances cannot reveal which row within a family generated them.
    repeated=[ImageSet(a.step,a.rgb[::4].repeat_interleave(4,0),a.z[::4].repeat_interleave(4,0)) for a in frames]
    from belief14 import evidence
    same=evidence(rig,w,repeated,True,belief,settings["learned"])["learned"].unflatten(0,(-1,4))
    assert (same-same[:,:1]).abs().max()<1.e-5
    y=pick(w,prob[:,-1].argmax(-1),True)
    a,names=score14(y,scene,prob[:,-1],labels)
    values=dict(zip(names,a.mean(0)))
    sensor=Gain(learned(13,seed),settings["velocity"])
    start=expand(dict(public,v=public["v"]+d["bias"]),4)
    (other,posterior),timing2=timed(lambda:bank(rig,net,start,frames,belief,settings["learned"],sensor),64)
    assert not other["violations"].any()
    joint=posterior["learned"][:,-1].argmax(-1)
    return dict(work_units=320,temporal=True,uniform=True,identical_exterior=True,identical_packets=True,
                permutation=gap,known=timing,joint=timing2,stats={k:float(values[k]) for k in ("pos","material","link","joint")},
                uncertain_acc=float((joint==labels).float().mean()))


@torch.no_grad()
def check(stage,seed):
    assert not (R/"lock.json").exists()
    strict()
    policy=read(R/"strategy.json")
    x={11:trial11,12:trial12,13:trial13,14:trial14}[stage](seed,policy["settings"])
    return dict(stage=stage,seed=seed,source="dev",status="PASS",settings=digest(R/"strategy.json"),**x)
