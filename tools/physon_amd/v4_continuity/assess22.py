"""Paired dynamic memory comparisons, including an interaction with the later load."""
import numpy as np
import torch
from common import solid,estimate,numpy,save
from scenes import prepare,oracle
from memory22 import sequential,clone_state,encode,decode,alter,restore,suffix,drive,T,END
from run22 import identical,scores


class Rebond:
    """A counterfactual new attachment at its current length, with zero initial elastic strain."""
    def __init__(self,m,world,mask):
        self.mesh=m
        length,_,_=m.geometry(world.x,world.v,m.a,m.b)
        self.scale=torch.where(mask,m.rest/length,1.)
        self.max_open=float(((length*self.scale/m.rest-1.).abs()*mask).max())
        if self.max_open>5.e-6:
            raise ValueError("Invalid stress-free rebond")

    def __getattr__(self,key):
        return getattr(self.mesh,key)

    def geometry(self,x,v,s,t):
        length,unit,speed=self.mesh.geometry(x,v,s,t)
        if s is self.mesh.a:
            # Distances for strain computation are rescaled. Unit vectors and physical speed stay physical.
            length=length*self.scale
        return length,unit,speed


def run_branch(m,p,est,net,state,arm,loaded):
    w=restore(m,p,est,net,state,False)
    mask=(w.first>0)&(w.first<=T)&(m.b<m.bound)
    if arm=="rebond":
        alter(m,w,"heal")
        w.m=Rebond(m,w,mask)
    else:
        alter(m,w,arm)
    y=suffix(m,w,drive(m,p) if loaded else {})
    return y


def effect(m,loaded,no,truth,drift):
    change=lambda a,b:a["x"][:,:,:m.bound]-b["x"][:,:,:m.bound]
    ref=change(truth,drift)
    pred=change(loaded,no)
    return dict(response=(pred-ref).norm(dim=-1).mean((1,2)),
                control=ref.norm(dim=-1).mean((1,2)),
                differential=pred.norm(dim=-1).mean((1,2)),
                end_response=(pred[:,-1]-ref[:,-1]).norm(dim=-1).mean(1))


def acquire(app,panel,split,start,n):
    m,rig,_,p,d,survey=prepare(app,split,"world",panel,start,n)
    ref=sequential(m,p,oracle(d),None)
    truth=suffix(m,ref,drive(m,p))
    drift=suffix(m,sequential(m,p,oracle(d),None),{})
    return m,rig,p,d,survey,ref,truth,drift


def experiment(app,panel,split,start,n,keep_example=False,shared=None):
    m,rig,p,d,survey,ref,truth,drift=acquire(app,panel,split,start,n) if shared is None else shared
    _,est=estimate(app,m,rig,p,survey)
    net=solid(app)
    w=sequential(m,p,est,net)
    snapshot=clone_state(w)
    data=encode(m,p,est,snapshot,app)
    continuous=suffix(m,w,drive(m,p))
    h,public,belief,restarted=decode(app,data)
    keep=suffix(h,restarted,drive(h,public))
    equal=identical(continuous,keep)
    window=(snapshot["first"]>0)&(snapshot["first"]<=T)&(m.b<m.bound)
    length,_,_=m.geometry(snapshot["x"],snapshot["v"],m.a,m.b)
    low=window&((length/m.rest-1.).abs()<.035)
    out=dict(relaxed=low.sum(1),old=window.sum(1),estimated=est["absent"].sum(1),missing=d["gap"].sum(1),
             mean_sd=est["sd"].mean(1),initial_error=(snapshot["x"][:,:m.bound]-ref.frames[T][0][:,:m.bound]).norm(dim=2).mean(1),
             init_motion=snapshot["v"][:,:m.bound].norm(dim=-1).mean(1),
             init_energy=.59*snapshot["v"][:,:m.bound].square().sum((1,2)),
             repr_mse=(est["material"]-d["field"]).square().mean(1))
    err=[float(y["residual"].max()) for y in (truth,drift,continuous,keep)]
    examples={}
    for arm in ("keep","heal","shuffle","history","near","rebond"):
        y=keep if arm=="keep" else run_branch(m,p,est,net,snapshot,arm,True)
        err.append(float(y["residual"].max()))
        q=scores(m,y,truth)
        if arm in ("keep","heal","rebond"):
            off=run_branch(m,p,est,net,snapshot,arm,False)
            err.append(float(off["residual"].max()))
            q.update(effect(m,y,off,truth,drift))
            q["coast"]=scores(m,off,drift)["position"]
            q["coast_new"]=scores(m,off,drift)["pred"]
            q["coast_target"]=scores(m,off,drift)["new"]
            q["impact_extra"]=q["pred"]-q["coast_new"]
            q["target_extra"]=q["new"]-q["coast_target"]
        out.update({arm+"_"+k:v for k,v in q.items()})
        if keep_example:
            examples[arm]=y
    none=~window.any(1)
    if none.any():
        for k in ("position","velocity","new","pred","response"):
            assert torch.equal(out["keep_"+k][none],out["heal_"+k][none]),k
    assert all(torch.isfinite(v).all() for v in out.values())
    out={k:numpy(v) for k,v in out.items()}
    info=dict(m=tuple(m.shape),b=len(p["x"]),max_residual=max(err),exact_fields=equal,
              state=str(data["digest"]),prefixes=3,suffixes=12,unique_arms=6,first=T,end=END)
    return out,info,(m,p,est,truth,ref,examples,data,drift) if keep_example else None
