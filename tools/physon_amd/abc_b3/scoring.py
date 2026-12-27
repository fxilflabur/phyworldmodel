"""B3 calibrated autonomous rollouts. The reference remains outside the physical update."""
import torch
import numpy as np
from trial import now,dump,save_rows,RECORD,read,digest,lock,locked,SEEDS,STEPS,utc,prior
from ledger import Work,event_scores,region
from base3 import old
from learn import Dual
from trial import S
import copy
from analysis_shared import records,stats
from fast import accelerate,fingerprints
import mechanics as M
from analysis_shared import details

PANELS=[("test",0),("test",64),("test",128),("test",192),("place",0),("place",64),("low",0)]



METHODS=("ft2","b2","tied","k","e","split")
SPLIT={f"d{i}{j}":(.25*i,.25*j) for i in (2,4) for j in (1,2,4)}
TIED={f"t{i}":(.25*i,.25*i) for i in (1,2,4)}
GRID={"ft2":(0.,0.),**SPLIT,**TIED}


def collection():
    files={k:v for row in details(RECORD,"b-fit") for k,v in row["weights"].items()}
    assert set(files)=={f"{head}_{s}.pt" for head in ("k","e","tied") for s in SEEDS}
    for name,h in files.items():assert digest(S/"models"/name)==h
    return files


def network(base,seed,arm,files,scale,fast=True):
    conv=accelerate if fast else lambda net:net
    if arm=="ft2":return conv(base)
    if arm=="b2":return conv(old(base,seed))
    a,b=scale
    def build(head,mix):
        net=copy.deepcopy(base)
        if mix>0:
            name=f"{head}_{seed}.pt"
            path=S/"models"/name
            assert digest(path)==files[name]
            state=torch.load(path,weights_only=True,map_location="cuda")["state"]
            target=net.bonds.state_dict()
            assert target.keys()==state.keys()
            net.bonds.load_state_dict({k:torch.lerp(v,state[k],mix) for k,v in target.items()})
        return conv(net)
    if arm.startswith("t"):return build("tied",a)
    net=build("k",a)
    net.bonds=Dual(net.bonds,build("e",b).bonds)
    return net.eval().requires_grad_(False)


def selection():
    rows=list(records(RECORD,"b-cal"))
    assert len(rows)==len(GRID)*64*8*2
    table={k:stats([r for r in rows if r["arm"]==k],64,2) for k in GRID}
    base=table["ft2"]
    def quality(arm):
        t=table[arm]
        return (t["vel"]/base["vel"]+max(0.,t["ke"]/base["ke"]-1.)
                +max(0.,t["pos"]/base["pos"]-1.02)+2*max(0.,base["f1"]-.01-t["f1"]))
    sp=min(SPLIT,key=quality)
    tie=min(TIED,key=quality)
    k,e=SPLIT[sp]
    chosen=dict(ft2=(0.,0.),b2=(1.,1.),tied=TIED[tie],k=(k,0.),e=(0.,e),split=(k,e))
    return dict(mix=chosen,scores={key:quality(key) for key in GRID},table=table,choices=(sp,tie))


def freeze():
    for phase in ("b-bench","b-traincheck","b-graph","b-fit","b-cal"):
        jobs=list(details(RECORD,phase))
        if phase=="b-traincheck":assert jobs[0]["isolated"] and jobs[0]["initial_match"]
        if phase=="b-cal":assert len(jobs)==8 and all(x["exact"] for x in jobs)
    cfg=dict(rng=62170821,bootstrap=50000,batch=64,panels=PANELS,accelerator=fingerprints(),models=METHODS,**selection())
    print("SEAL",lock(collection(),cfg))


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
def run(job,cal=False):
    if cal:
        seed=job
        split,start="cal",0
        files=collection();mix=GRID
    else:
        cfg=locked()
        assert cfg["accelerator"]==fingerprints()
        files=read(RECORD/"lock.json")["weights"]
        seed=SEEDS[job//len(PANELS)]
        split,start=PANELS[job%len(PANELS)]
        mix=cfg["mix"]
    arms=list(mix)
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
        shift=(seed+job+at)%len(arms)
        for arm in arms[shift:]+arms[:shift]:
            net=network(base,seed,arm,files,mix[arm])
            t1=now()
            z=M.observe(m,net,obs,u,at)
            audit=Trace(m,ref,at)
            y=M.rollout(m,c,h,z,net,limits[at],monitor=audit)
            t2=now()
            if cal and arm in ("t4","d44"):
                plain=network(base,seed,arm,files,mix[arm],False)
                z0=M.observe(m,plain,obs,u,at)
                check=M.rollout(m,c,h,z0,plain,limits[at])
                M.equal(check,y,("x","v","first","damage","haz"))
                del check,z0,plain
            q=M.metrics(y,ref,obs["first"])
            q.update(audit.values(y))
            q.update(event_scores(m,y,ref,loc))
            q.update(align(cache,audit,loc))
            rows.extend(M.export(q,seed=seed,arm=arm,split=split,offset=start,origin=at//4))
            t3=now()
            timing.append(dict(arm=arm,at=at,elapsed=t2-t1,scoring=t3-t2,n=64,kinetic_gap=float(audit.peak.max())))
            viol.append(float(y["residual"].max()))
            print("B3",job,seed,split,at,arm,float(q["vel"].mean()),round(t2-t1,3),flush=True)
            del y,audit,net

    label="cal" if cal else "confirm"
    return dict(**save_rows(label+"_"+str(job),rows),physics=max(viol),violations=0,work_units=len(rows),
                exact=cal,reference_units=128,preparation=pre,timing=timing,wall_s=now()-tic)


if __name__=="__main__":freeze()
