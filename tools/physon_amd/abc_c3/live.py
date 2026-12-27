"""Serial physical execution. No counterfactual bank is accepted by the controller or this procedure."""
import torch
import apparatus as sim
from perception import instruments,sensors
from policy import precommit,adapt,requests,JOINT,SECOND


@torch.no_grad()
def online(split,start,count,world,policy,twin=False,trace=False,steps=sim.STEPS):
    rig=sim.Rig(12 if split in ("place","both","widebench") else 8)
    pr,geo=sim.specimens(rig,split,start,count,twin=twin)
    task=requests(geo.device,not JOINT)
    g=len(task)
    order,blind=precommit(policy,geo,task)
    repeat=lambda a:a.repeat_interleave(g,0)
    p=sim.pick(pr,repeat(torch.arange(count,device=geo.device)))
    nom,basis=[repeat(x) for x in instruments(geo,rig.width)]
    i=order.flatten()
    state=sim.initial(p)
    state,r1=sim.measure(rig,p,state,i,0)
    sig1=torch.stack([r1,torch.zeros_like(r1)],1)
    path=torch.stack([i,i.new_full(i.shape,-1)],1)
    ident=sensors(nom,basis,path,sig1)
    # This is the only path from the simulator to the second choice.
    pair=adapt(policy,geo,task,order,ident[:,0].reshape(count,g,22))
    j=torch.tensor(SECOND,device=i.device)[i,pair.flatten()%5]
    assert (i!=j).all()
    state,r2=sim.measure(rig,p,state,j,1)
    sig2=torch.stack([r1,r2],1)
    s=sensors(nom,basis,torch.stack((i,j),1),sig2)
    est,y=world(repeat(geo),s)
    y[...,2:]=y[...,2:].clamp_min(0.)
    if JOINT:
        from mission import terms
        # One chosen trajectory for each goal. No other trial can enter its attention.
        raw=terms(y.view(count,g,16,4,4))["terminal"]
        ids=torch.arange(g,device=i.device)
        score=raw[:,ids,ids]
        choice=score.argmin(-1).flatten()
    else:
        choice=(torch.arange(count,device=i.device)+start)%16
    actual,faults=sim.execute(rig,p,state,choice,steps=steps,audit=True)
    material,expense=sim.labels(rig,p,state)
    assert not expense[:,2].any()
    result=dict(pair=pair+7,blind=blind+7,signal=sig2,estimate=est,action=choice,actual=actual,expense=expense,
                material=material,prediction=y[torch.arange(len(y),device=i.device),choice],diagnostics=faults)
    if trace:result.update(geometry=geo,readout=y)
    return result


def verify(d,z,path,blind,pred,action):
    n,g=path.shape
    row=torch.arange(n,device=path.device).repeat_interleave(g)
    key=path.flatten()
    assert torch.equal(d["pair"],path) and torch.equal(d["blind"],blind)
    if JOINT:
        assert torch.equal(action,d["action"]),int((action!=d["action"]).sum())
    a=d["action"]
    pairs={"reading":(d["signal"],z["read"][row,key]),
           "estimate":(d["estimate"],pred[row,key]),
           "material":(d["material"],z["param"][row,key]),
           "physical":(d["actual"],z["out"][row,key,a]),
           "cost":(d["expense"],z["cost"][row,key])}
    delta={k:float((v-w).abs().max()) for k,(v,w) in pairs.items()}
    assert max(delta.values())<1.e-5,delta
    return dict(count=len(a),maximum=delta,invariants=d["diagnostics"].tolist(),exact_decisions=True)
