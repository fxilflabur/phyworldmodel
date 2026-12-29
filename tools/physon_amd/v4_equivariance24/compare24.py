"""Matched inference and controls, with a new rollout from every intervened state."""
import torch
import numpy as np
from env24 import numpy,clock
from network24 import make_features,predict,normalized
from signals24 import basis
from world24 import relabel,move_mass,observe,simulate,restore
from metrics24 import differences,exposure,evaluate


def binary(app,m,p,raw,sort=True):
    """FT19R under the same nominal observations. Only this baseline has a material-order heuristic."""
    if p["materials"].size(1)!=2:
        raise ValueError("Binary baseline only")
    t=app.app
    u=t.primary
    model=app.physics
    if sort:
        flag=p["materials"][:,0,0]>p["materials"][:,1,0]
        shell=p["shell"]
        q=dict(p,materials=torch.where(flag[:,None,None],p["materials"].flip(1),p["materials"]),
               shell=torch.where(flag[:,None]&(shell>=0),1-shell,shell))
    else:
        q=p
        flag=torch.zeros(len(p["x"]),device=m.device,dtype=torch.bool)
    z=u.reader.estimate(m,u.model("B"),raw,q,t.policy["prior"],t.policy["decode"])
    z["uncertain"]=u.aux.supplemental(m,q,model,raw,z,u.model("E"))
    new=t.material.correct(m,q,model,raw,z,t.model("B"),t.policy["field"])
    mu=torch.where(flag[:,None],1.-new["material"],new["material"])
    return dict(prob=torch.stack((1.-mu,mu),2),gaps=new["prob"],absent=new["absent"])


def existing(app,m,rig,p,frames,twins=True):
    # Preserve the legacy measurement and nominal solver. Actual motion uses the common compositional operator.
    return app.app.primary.mgmt.observe(m,rig,p,app.physics,frames,twins)


def posterior(app,m,rig,p,images,models,policy,matched=True,refined=False):
    raw=observe(m,rig,p,app.physics,images,matched)
    d=make_features(m,p,raw,basis(m,p,app.physics,raw))
    out={k:predict(m,v,d,*policy[k]) for k,v in models.items() if k in ("set","slot")}
    if refined:
        from update24 import reconsider
        out["refined"]=reconsider(m,app.physics,p,raw,out["set"],models["refined"],policy["refined"])
    return out,raw


def trial(app,inputs,models,policy,record=False,refined=False,check_all=True):
    # Scoring-only objects are kept out of posterior(), relabel() and simulate().
    m,rig,p,images,hidden,permutations,ref,probe=inputs
    k=p["materials"].size(1)
    n=len(p["x"])
    u=app.physics
    start=clock()
    objects,raw=posterior(app,m,rig,p,images,models,policy,True,refined)
    name="refined" if refined else "set"
    target=objects[name]
    perm=permutations[::2].repeat_interleave(2,0)
    q=relabel(p,perm)
    alternate,raw2=posterior(app,m,rig,q,images,models,policy,True,refined)
    elapsed=clock()-start
    mu=target["prob"]
    rows={"uniform":dict(target,prob=torch.full_like(mu,1./k)),
          "exchange":dict(target,prob=mu[torch.arange(n,device=m.device)^1])}
    shell=torch.zeros(n,k,device=m.device)
    shell.scatter_add_(1,p["shell"][:,m.faces],torch.ones(n,len(m.faces),device=m.device))
    rows["shell"]=dict(target,prob=(shell/shell.sum(1,keepdim=True))[:,None].expand_as(mu))
    if k==2:
        old_input=existing(app,m,rig,p,images)
        rows["sorted"]=binary(app,m,p,old_input,True)
        if check_all:
            rows["raw"]=binary(app,m,p,old_input,False)
    rows.update(objects)
    measures={}
    errs=[float(ref["residual"].max()),float(probe.max())]
    examples={}
    reset=0
    for label,est in rows.items():
        main=label==name
        y=simulate(m,p,u,est,record=main or label=="sorted",cutpoint=main)
        measures.update({label+"_"+key:v for key,v in evaluate(m,y,ref,p,est,hidden).items()})
        errs.append(float(y["residual"].max()))
        if main or label=="sorted":
            measures.update({label+"_"+key:v for key,v in exposure(m,y,ref).items()})
        if main:
            z=simulate(m,q,u,alternate[name],True,False)
            witness=differences(m,p,models,target,alternate[name],perm,y,z)
            errs.append(float(z["residual"].max()))
            measures.update(witness)
            # Reidentify the same saved object in a new label space; restart, without the first 80 steps.
            output=restore(m,q,u,dict(est,prob=move_mass(est["prob"],perm)),y["state"])
            measures["resume_x"]=numpy((output["x"]-y["x"][:,21:]).abs().flatten(1).amax(1))
            measures["resume_first"]=numpy((output["first"]!=y["first"]).sum(1))
            errs.append(float(output["residual"].max()))
            reset=1
            del z,output
        if record:
            examples[label]=dict(x=y["x"],v=y["v"],first=y["first"],**est)
            if main:
                examples["checkpoint"]=y["state"]
                examples["alternate"]=alternate[name]
        del y
    for label in ("slot","set"):
        if label in objects:
            delta=move_mass(objects[label]["prob"],perm)-alternate[label]["prob"]
            measures[label+"_permutation"]=numpy(delta.abs().flatten(1).amax(1))
            measures[label+"_permutation_gap"]=numpy((objects[label]["gaps"]-alternate[label]["gaps"]).abs().amax(1))
    measures["optical_delta"]=numpy((raw-raw2).abs().flatten(1).amax(1))
    measures["available"]=numpy((raw[...,3]>0).float().flatten(1).mean(1))
    assert all(v.shape==(n,) and np.isfinite(v).all() for v in measures.values())
    assert max(errs)<=2.e-5
    info=dict(materials=k,position=len(m.core),links=len(m.edges),cases=n,arms=list(rows),seed=app.seed,
              residual=max(errs),full_forecasts=len(rows)+1,continuations=reset,optical_seconds=elapsed,
              wall=clock()-start)
    return measures,info,examples


def assay(app,stage,panel,start,n):
    from families24 import acquire
    m,rig,p,images,hidden,perm,err=acquire(app,stage,panel,start,n)
    ref=simulate(m,p,None,hidden)
    return (m,rig,p,images,hidden,perm,ref,err)


def quality(data):
    vals={k:float(v.mean()) for k,v in data.items()}
    lines={k:round(v,7) for k,v in vals.items() if k.endswith(("_location","_mix","_brier"))}
    lines.update({k:float(data[k].max()) for k in ("prob_delta","gap_delta","force_delta","x_delta","broken_delta","resume_x","resume_first")})
    return lines
