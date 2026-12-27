"""Mechanism checks restricted to development cases. Never consult official inputs here."""
from dataclasses import replace
import numpy as np
import torch
from world4 import strict
from trial7d import build,route
from pilot7 import elapsed,packets
from observer7 import prior_view
from paper import load
from confidence8 import evaluate as scores,cost,settings,ConfidenceWorld,rollout
from quality9 import render,readings,summarize
from optical9 import simulate,tracker,VideoInput
from camera9 import CameraFrame,MODES,plane,WIDTH
from gate32 import R


class Intervene:
    """Controlled synthetic sensor evidence used only for the causal recovery test."""
    def __init__(self,net):
        self.net=net
        self.level=.9

    def motion(self,m,a):
        return self.net.motion(m,a)

    def material(self,m,a,h,old,remember):
        state,v,logit=self.net.material(m,a,h,old,remember)
        v[...,4]=self.level
        return state,v,logit


def guard8(seed):
    m,base,methods=build(seed)
    d=load("dev")
    view=prior_view(d)
    pack=packets(m,d,True)
    entry=methods["HR"]
    fixed=settings()
    fake=Intervene(entry[0])
    controls={}
    for kind in ("HOLD","REVISE","ENERGY"):
        fake.level=.9
        w=ConfidenceWorld(m,base,fake,*view,kind,entry[2],fixed)
        w.advance(36)
        w.observe(pack[0])
        suspects=w.pending.clone()
        hard=w.first<=144
        assert suspects.any() and hard.any()
        w.advance(40)
        alive=w.first>256
        fake.level=.05
        w.observe(pack[1])
        mask=suspects&alive&pack[1].known&~pack[1].broken
        assert mask.any() and (w.first[hard]<=144).all()
        assert bool(w.pending[mask].all())==(kind=="HOLD")
        recovered=int((mask&~w.pending).sum())
        assert (recovered==int(mask.sum()))==(kind!="HOLD")
        force=w.advance(41,True)[0][3]
        assert not force[hard].any()
        controls[kind]=dict(pairs=int(mask.sum()),recoveries=recovered,locked=int(hard.sum()),zero_force=True)
    y0=route(m,base,entry,view,pack)
    y=rollout(m,base,entry,view,pack,"HR",fixed)
    assert all(torch.equal(y0[k],y[k]) for k in ("x","v","first","cum","cause","residual"))
    reports={}
    for k in ("HOLD","REVISE","ENERGY"):
        out,t=elapsed(lambda:rollout(m,base,entry,view,pack,k,fixed))
        values=scores(out,d)
        reports[k]=dict(**cost(values),timing=t,closure=float(abs(values[:,-2:]).max()))
    return dict(status="PASS",source="dev",parity=True,intervention=controls,paths=reports,work_units=5*64)


def guard9(seed):
    m,base,methods=build(seed)
    d=load("dev")
    view=prior_view(d)
    frames,labels=render(d,"dev",0)
    obs=tracker(seed,"VD")
    inputs=VideoInput(view[0]["x"][:,-1],frames[0],obs,"VD")
    blank=CameraFrame(36,torch.full_like(frames[1].rgb,18),torch.zeros_like(frames[1].depth))
    packet=inputs.packet(m,d["x"][:,32],blank)
    assert not packet.seen.any() and not packet.xy.any()
    try:
        inputs.packet(m,d["x"][:,32],blank)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate accepted")
    controls={}
    for mode in (*MODES,"A"):
        sensor=tracker(seed,mode) if mode!="A" else None
        y,t=elapsed(lambda:simulate(m,base,methods["HR"],view,frames,sensor,mode))
        measured=readings(d,y,labels,mode)
        controls[mode]=dict(timing=t,**summarize(measured))
        if mode=="VD":
            early=y
    # No prediction input is allowed to carry any exact future observation or visibility label.
    changed={k:v.clone() for k,v in d.items()}
    changed["v"].fill_(float("nan"))
    changed["x"][:,33:]=float("nan")
    changed["first"][changed["first"]>128]=129
    v=prior_view(changed)
    assert all(torch.equal(z[k],a[k]) for z,a in zip(v,view) for k in z)
    blocked=[*frames[:3],*[CameraFrame(f.frame,torch.full_like(f.rgb,18),torch.zeros_like(f.depth)) for f in frames[3:]]]
    late=simulate(m,base,methods["HR"],v,blocked,obs,"VD")
    assert torch.equal(late["x"][:,:12],early["x"][:,:12])
    assert torch.equal(late["v"][:,:12],early["v"][:,:12])
    assert not torch.equal(late["x"][:,-1],early["x"][:,-1])
    last=simulate(m,base,methods["HR"],view,frames,obs,"VD",settings())
    assert not last["violations"].any()
    return dict(status="PASS",source="dev",hidden_targets=True,blocked=True,blank=True,duplicate=True,arms=controls,
                future_gap=float((late["x"][:,-1]-early["x"][:,-1]).abs().max()),work_units=7*64)


def guard10(seed):
    from check10 import replay
    from bodies10 import Mesh3,cases,model_inputs,STEPS
    from train10 import trained
    from dynamics10 import evolve
    from evaluate10 import metrics,ARMS
    m=Mesh3("cuda")
    net=trained(seed)
    d=cases(m,"dev",0,64)
    state=model_inputs(d)
    ref=evolve(m,state)
    refined=evolve(m,state,factor=2)
    labels=[]
    for i in range(4):
        y=replay(m,{k:t[i].cpu().numpy() for k,t in d.items()})
        dx=float(abs(y["x"]-ref["x"][i].cpu().numpy()).max())
        dv=float(abs(y["v"]-ref["v"][i,-1].cpu().numpy()).max())
        switches=int((y["first"]!=ref["first"][i].cpu().numpy()).sum())
        assert dx<.0002 and dv<.0004 and switches==0 and y["hit"]==float(ref["hit"][i])
        labels.append(dict(index=i,position=dx,velocity=dv,different_breaks=switches,hit=y["hit"],
                           impulse_difference=abs(y["impulse"]-float(ref["impulse"][i]))))
    reports={}
    for k in ARMS:
        out,perf=elapsed(lambda:evolve(m,state,net,k))
        if k=="multi":
            proposed=out
        if k=="uncut":
            assert (out["first"]>STEPS).all()
        if k=="ghost":
            assert not out["impulse"].any()
        row=metrics(m,state,out,ref)
        reports[k]=dict(timing=perf,pos=float(row[:,0].mean()),vel=float(row[:,1].mean()))
    quiet=evolve(m,model_inputs(cases(m,"miss",0,64)),net)
    assert not quiet["impulse"].any() and not (quiet["first"]<=STEPS).any()
    # Rigid rotation by 180 degrees. Pair geometry is unchanged even at switch surfaces.
    rotation=d["x"].new_tensor([-1.,1.,-1.])
    alt=dict(state,x=d["x"]*rotation,v=d["v"]*rotation)
    rot=evolve(m,alt,net)
    assert torch.equal(rot["first"],proposed["first"])
    gap=float((rot["x"]-proposed["x"]*rotation).abs().max())
    assert gap<.0001
    # Changing the acceleration law via the material tokens has to reach motion.
    assert reports["multi"]["pos"]!=reports["homogeneous"]["pos"]
    finer=metrics(m,state,ref,refined)
    return dict(status="PASS",source="dev",numpy=labels,methods=reports,zero_contact=True,rotation_gap=gap,
                refinement=dict(position=float(finer[:,0].mean()),velocity=float(finer[:,1].mean()),
                                impulse=float(finer[:,22].mean())),work_units=64*8)


@torch.no_grad()
def evaluate(arm,seed):
    assert not (R/"lock.json").exists()
    strict()
    return {"qual8":guard8,"qual9":guard9,"qual10":guard10}[arm](seed)
