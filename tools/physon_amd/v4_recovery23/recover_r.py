"""Causal optical motion correction with matched interventions. Scoring is kept separate."""
import torch
from frozen import numpy,solid
from images_r import acquisition,prior,reversed_twins
from memory22 import clone_state,restore,encode,decode,alter,drive,suffix
from writeback import inputs,predict,correct
from run22 import scores,identical
from assess23 import metrics
from reconcile20 import Reconciled,reconcile
from timing23 import Clock


def controlled(app,shown,state,posterior,delta,gain,heal=False,checkpoint=False):
    m,p=shown[4],shown[6]
    w=restore(m,p,posterior,solid(app),state,False)
    charge=None
    if delta is not None:
        charge=correct(m,p,w,delta,gain)
    if not torch.equal(w.first,state["first"]) or not torch.equal(w.live,state["live"]):
        raise AssertionError("The observation decoder changed the structural graph")
    if heal:
        alter(m,w,"heal")
    if checkpoint:
        data=encode(m,p,posterior,clone_state(w),app)
        _,_,_,cold=decode(app,data)
        restarted=suffix(m,cold,drive(m,p))
    y=suffix(m,w,drive(m,p))
    if checkpoint:
        identical(y,restarted)
    return y,charge


def experiment(app,model,policy,shared,example=False):
    shown,truth=shared
    m,rig,p,frames=shown[4:]
    est,w,z=prior(app,shown)
    state=clone_state(w)
    obs=predict(model,z)
    rule=predict(None,z)
    swapped=predict(model,inputs(m,rig,p,est,w,reversed_twins(frames)))
    arms={}
    for key,motion,gain in (("base",None,None),("direct",rule,policy["direct"]),("learned",obs,policy["learned"]),
                            ("healed",obs,policy["learned"]),("swapped",swapped,policy["learned"])):
        arms[key]=controlled(app,shown,state,est,motion,gain,heal=key=="healed",checkpoint=key=="learned")
    if not z["features"][...,3].any():
        assert not obs.any()
        for key in ("direct","learned","swapped"):
            identical(arms["base"][0],arms[key][0])
    all_metrics={}
    errors=[float(truth["residual"].max())]
    for key,(y,charge) in arms.items():
        all_metrics.update({key+"_"+name:numpy(v) for name,v in scores(m,y,truth).items()})
        if charge is not None:
            for i,name in enumerate(("momentum","spin","kinetic")):
                all_metrics[key+"_"+name]=numpy(charge[:,i])
        errors.append(float(y["residual"].max()))
    all_metrics["visible"]=numpy((z["features"][...,3]>0).float().mean((1,2)))
    info=dict(max_residual=max(errors),paths=6,exact=12,topology_unchanged=True)
    return all_metrics,info,arms if example else None


def instrument(app,m,p,est,delta,gain,offset,base_world):
    net=solid(app)
    w=m.world(p,net,est["material"],est["absent"])
    controller=app.primary.model("V")
    cfg=app.policy["volume"][1]
    if offset is not None:
        meter=Clock(m,w,controller,est,cfg,True).configure(est).attach(offset,(.2,.05,96),False)
    else:
        meter=Reconciled(m,w,controller,est,cfg,True).configure(est)
    try:
        w.advance(80)
        for k in ("x","v","live","first","neighbors"):
            assert torch.equal(getattr(w,k),getattr(base_world,k)),k
        charge=correct(m,p,w,delta,gain)
        assert torch.equal(w.first,base_world.first)
        y=w.finish()
        assert len(meter.steps)==160
        force,loss=zip(*meter.steps)
        budget=torch.stack(meter.log,1)
        assert (budget[...,0]-budget[...,1]).max()<=1.e-4
        y.update(pair=torch.stack(force,1),loss=torch.stack(loss,1),budget=budget,charge=charge)
        return y
    finally:
        w.net,w.m=meter.inner,meter.base
        meter.w=None


def timeline(app,model,policy,clock,shared):
    shown,truth=shared
    m,rig,p,frames=shown[4:]
    est,w,z=prior(app,shown)
    obs=predict(model,z)
    errors=[float(truth["residual"].max())]
    rows={}
    first=None
    for arm in ("base","observed","timed"):
        if arm=="base":
            y=reconcile(m,p,est,solid(app),"notch",app.primary.model("V"),app.policy["volume"][1])
        else:
            y=instrument(app,m,p,est,obs,policy["learned"],clock if arm=="timed" else None,w)
            if arm=="observed":
                first={k:y[k][:,:25].clone() for k in ("x","v","energy")}
            else:
                for k in first:
                    assert torch.equal(y[k][:,:25],first[k]),k
        rows.update({arm+"_"+name:numpy(v) for name,v in metrics(m,y,truth).items()})
        errors.append(float(y["residual"].max()))
        del y
    return rows,dict(max_residual=max(errors),paths=3,first96_exact=True)


def shared_input(app,stage,panel,start,n):
    shown,ref=acquisition(app,stage,panel,start,n)
    if panel=="notch":
        return shown,ref.finish()
    return shown,suffix(shown[4],ref,drive(shown[4],shown[6]))
