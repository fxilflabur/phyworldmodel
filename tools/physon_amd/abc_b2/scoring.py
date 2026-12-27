"""Frozen autonomous dynamics, post-hoc force alignment and paired event scoring."""
import torch
import numpy as np
from trial import now,dump,save_rows,RECORD,read,digest,lock,locked,SEEDS,STEPS,utc,prior
from ledger import Work,event_scores,region
from compat import network,control,ARMS2,collection
from fast import accelerate,fingerprints
import mechanics as M
from analysis_shared import details

PANELS=[("test",0),("test",64),("test",128),("test",192),("place",0),("place",64),("low",0)]


def freeze():
    for phase in ("b-traincheck","b-fitdev","b-parity","b-fit","b-graph","b-probe"):
        rows=list(details(RECORD,phase))
        if phase=="b-parity":assert all(r["exact"] and r["accelerator"]==fingerprints() for r in rows)
    cfg=dict(rng=52160851,bootstrap=50000,batch=64,panels=PANELS,accelerator=fingerprints(),models=ARMS2)
    print("SEAL",lock(collection(SEEDS),cfg))


def reference_forces(m,ref,t,rate):
    # This scoring cache is shared by all five predictions. No model receives it.
    f=[]
    ref_imp=torch.zeros_like(ref["x"][:,0])
    for j in range(128):
        st,u=m.geometry(ref["x"][:,j])
        live=ref["first"]>j+rate
        true=m.scatter((st*t["k"]*live)[...,None]*u)
        if j%4==3:f.append(true)
        ref_imp+=.03*true
    return torch.stack(f,1),ref_imp


class Trace(Work):
    def __init__(self,m,ref,at):
        super().__init__(m,ref,at)
        self.force=[];self.imp=None

    def __call__(self,j,x,v,force,ext,nxt,st,k,live,broken):
        super().__call__(j,x,v,force,ext,nxt,st,k,live,broken)
        if j%4==3:self.force.append(force)
        self.imp=force*.03 if self.imp is None else self.imp+force*.03


def align(cache,record,loc):
    _,valid,near=loc
    target,ref_imp=cache
    err=torch.stack(record.force,1)-target
    area=near&valid[:,None]
    num=area.sum(1).clamp_min(1.)
    signal=err.norm(dim=-1).mean(1)
    return dict(force=signal.mean(1),near_force=(signal*area).sum(1)/num,
                internal_impulse=(record.imp-ref_imp).norm(dim=-1).mean(1),
                near_internal=((record.imp-ref_imp).norm(dim=-1)*area).sum(1)/num)


@torch.no_grad()
def run(job,dev=False):
    if dev:
        seed=101+job
        split,start="dev",0
        files=collection((seed,))
    else:
        cfg=locked()
        assert cfg["accelerator"]==fingerprints()
        files=read(RECORD/"lock.json")["weights"]
        seed=SEEDS[job//len(PANELS)]
        split,start=PANELS[job%len(PANELS)]
    m=M.mesh()
    base,limits=prior(m,seed)
    rows=[];timing=[];viol=[];pre=[];tic=now()
    for at in STEPS:
        t0=now()
        obs,u,c,p,truth,r=M.make(m,split,start,64,at)
        h=M.drive(m,c,p,at)
        ref=M.advance_ref(m,c,r,truth,128,h)
        loc=region(m,ref,at)
        cache=reference_forces(m,ref,truth,at)
        pre.append(now()-t0)
        shift=(seed+job+at)%len(ARMS2)
        for arm in ARMS2[shift:]+ARMS2[:shift]:
            net=accelerate(network(base,seed,arm,files))
            t1=now()
            kw=control(m,obs,arm,at,limits[at])
            z=M.observe(m,net,obs,u,at)
            audit=Trace(m,ref,at)
            y=M.rollout(m,c,h,z,net,limits[at],monitor=audit,**kw)
            t2=now()
            q=M.metrics(y,ref,obs["first"])
            q.update(audit.values(y))
            q.update(event_scores(m,y,ref,loc))
            q.update(align(cache,audit,loc))
            rows.extend(M.export(q,seed=seed,arm=arm,split=split,offset=start,origin=at//4))
            t3=now()
            timing.append(dict(arm=arm,at=at,elapsed=t2-t1,scoring=t3-t2,n=64,kinetic_gap=float(audit.peak.max())))
            viol.append(float(y["residual"].max()))
            print("B2",job,seed,split,at,arm,float(q["vel"].mean()),round(t2-t1,3),flush=True)
            del y,audit,net
    label="dev" if dev else "confirm"
    return dict(**save_rows(label+"_"+str(job),rows),physics=max(viol),violations=0,work_units=len(rows),
                reference_units=128,preparation=pre,timing=timing,wall_s=now()-tic)


if __name__=="__main__":freeze()
