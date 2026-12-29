"""Non-evaluation examples drawn deterministically from a separate namespace."""
import torch
import numpy as np
from common import runtime,save,load,sha,solid,estimate,numpy,write,RECEIPT,ROOT,SEEDS
from study import controller


def mesh(m):
    return dict(a=m.a,b=m.b,core=m.mask,ref=m.ref,bound=np.array(m.bound),shape=np.array(m.shape))


def moments(w):
    return torch.stack([w.frames[j][0] for j in range(0,81,4)],1)


@torch.no_grad()
def world(app):
    import assess22 as W
    from memory22 import sequential,drive,suffix,encode,clone_state,resume
    from run22 import identical
    m,rig,p,d,survey,ref,truth,drift=shared=W.acquire(app,"base","demo",0,32)
    scores,info,args=W.experiment(app,"base","demo",0,32,True,shared)
    m,p,est,truth,ref,arms,checkpoint,drift=args
    prefix=sequential(m,p,est,solid(app))
    # Use three fixed selection rules. No examples from the score panels.
    gain=scores["heal_position"]-scores["keep_position"]
    candidates=np.where((scores["old"]>0)&(scores["keep_actual"]>0))[0]
    order=candidates[np.argsort(gain[candidates])]
    ids=np.array([order[len(order)//2],order[-1],order[0]])
    idx=torch.as_tensor(ids,device=m.device)
    data=mesh(m)
    data["ids"]=ids
    data["observed"]=moments(ref)[idx]
    data["prediction"]=moments(prefix)[idx]
    data["steps"]=np.arange(0,161,4)
    for name,branch in dict(truth=truth,**arms).items():
        for field in ("x","first","anchor","energy"):
            data[name+"_"+field]=branch[field][idx]
    data["coast"]=drift["x"][idx]
    for k,v in scores.items():
        data["metric_"+k]=v[ids]
    save(RECEIPT/"world.npz",data)
    # A single standard specimen, regenerated at that batch size, for the public resume API.
    i=int(ids[0])
    sub=lambda d:{k:v[i:i+1].clone() for k,v in d.items()}
    pr,belief=sub(p),sub(est)
    w=sequential(m,pr,belief,solid(app))
    state=encode(m,pr,belief,clone_state(w),app)
    save(RECEIPT/"state.npz",state)
    target=suffix(m,w,drive(m,pr))
    loaded=resume(app,RECEIPT/"state.npz")
    assert str(loaded.pop("parent_digest"))==str(state["digest"])
    identical(target,loaded)
    save(RECEIPT/"uninterrupted.npz",target)
    print("WORLD",ids.tolist(),str(state["digest"]),flush=True)


@torch.no_grad()
def events(app):
    from recheck21 import experiment
    from volume13 import DATES
    net,v1,config,policy=controller("events",101,None)
    _,meta,args=experiment(app,net,v1,config,policy,"base","demo",0,32,True)
    m,truth,nominal,old,y,times,first,rule,new,audit,observed,images=args
    # First three pairs in input order, all four interventions from the same exterior and interior.
    ids=np.array([0,1,2,3,8,9,10,11,16,17,18,19])
    ix=torch.as_tensor(ids,device=m.device)
    data=mesh(m)
    data.update(ids=ids,steps=np.arange(0,161,4),times=times[ix],exposures=np.asarray(DATES),
                first_trigger=first[ix],explicit=rule[ix],second=new[ix],confidence=audit[ix,:,2],
                rgb=torch.stack([p.rgb[ix] for p in images],1))
    for name,branch in (("truth",truth),("dry",nominal),("old",old),("stream",y)):
        for key in ("x","first"):
            data[name+"_"+key]=branch[key][ix]
    save(RECEIPT/"events.npz",data)
    print("EVENTS",ids.tolist(),flush=True)


@torch.no_grad()
def breaks(app):
    from assess23 import experiment
    model,option=controller("breaks",101,None)
    scores,_,args=experiment(app,model,option,"long","demo",0,32,True)
    m,truth,paths=args
    valid=np.where(scores["joint_truth"]>0)[0]
    q=scores["timing_tp"]-scores["joint_tp"]
    order=valid[np.argsort(q[valid])]
    ids=np.array([order[len(order)//2],order[-1],order[0]])
    ix=torch.as_tensor(ids,device=m.device)
    data=mesh(m)
    data.update(ids=ids,steps=np.arange(0,161,4))
    for name,b in dict(truth=truth,**paths).items():
        for key in ("x","first"):
            data[name+"_"+key]=b[key][ix]
    for k,v in scores.items():
        data["metric_"+k]=v[ids]
    save(RECEIPT/"breaks.npz",data)
    print("BREAKS",ids.tolist(),flush=True)


if __name__=="__main__":
    app=runtime()
    world(app)
    breaks(app)
    events(app)
    write(RECEIPT/"sources_demo.json",dict(seed=101,split="demo",files={f.name:sha(f) for f in sorted(RECEIPT.glob("*.npz"))}))
