"""Serial controller. Neither an unchosen measurement nor a hidden parameter can enter a query."""
import torch
from perception import instruments,sensors
from belief import estimate
from grip import public_key,Rig,wide
from planning import consequences,risk_score,summarize
from mission import requests,G
from stopper import propose,update


def evaluate_prefix(model,tape,moments,geo,cal,path,signal,q):
    # Exactly the observed history, padded with unavailable slots, never a complete trajectory table.
    input=sensors(*cal,path,signal)
    key=public_key(geo)
    pred=estimate(model,tape,geo,input,key)
    state=consequences(pred,key,moments)
    costs=risk_score(state,q)
    info=summarize(pred,state,costs)
    idx=torch.arange(len(geo),device=geo.device)
    task=idx%G
    features=torch.cat((info[idx,task],input[:,0]),1)
    return features,costs[idx,task],pred


def apply(m,pr,z,choice,slot):
    import apparatus as sim
    # The simulator is called only for those specimens whose policy actually requests a measurement.
    active=(choice>=0).nonzero().flatten()
    readings=m.ref.new_zeros(len(choice),len(sim.WAVE))
    if not len(active):return z,readings
    partial,h=sim.measure(m,sim.pick(pr,active),tuple(a[active] for a in z),choice[active],slot)
    updated=tuple(a.index_copy(0,active,b) for a,b in zip(z,partial))
    readings[active]=h
    return updated,readings


@torch.no_grad()
def execute(split,n,model,policy,tape,moments,q,margin,steps=160,offset=0,twin=False):
    import apparatus as sim
    m=Rig(12 if wide(split) else 8)
    public,geo=sim.specimens(m,split,offset,n,twin=twin)
    base=torch.arange(n,device=geo.device).repeat_interleave(G)
    spec=sim.pick(public,base)
    g=geo[base];goals=requests(geo.device).repeat(n,1)
    cal=tuple(t[base] for t in instruments(geo,m.width))
    count=len(base)
    path=torch.full((count,2),-1,dtype=torch.long,device=m.device)
    signal=g.new_zeros(count,2,7)
    before,_,_=evaluate_prefix(model,tape,moments,g,cal,path,signal,q)
    gains=policy.initial(g,goals,before)
    pre,first=propose(gains,margin)
    path[:,0]=first
    state,h1=apply(m,spec,sim.initial(spec),first,0)
    signal[:,0]=h1
    observed,_,_=evaluate_prefix(model,tape,moments,g,cal,path,signal,q)
    next_gain=policy.conditional(g,goals,observed,first.clamp_min(0))
    decided=update(first,next_gain,margin)
    second=m.paths[decided,1]
    state,h2=apply(m,spec,state,second,1)
    signal[:,1]=h2;path[:,1]=second
    assert torch.equal(m.paths[decided],path)
    _,costs,pred=evaluate_prefix(model,tape,moments,g,cal,path,signal,q)
    action=costs.argmin(-1)
    # No reference consultation occurred before the final action index was fixed.
    out,checks=sim.execute(m,spec,state,action,steps=steps,audit=True)
    material,expense=sim.labels(m,spec,state)
    assert not expense[:,2].any()
    return dict(pair=decided.view(n,G),pre=pre.view(n,G),choice=action.view(n,G),read=signal,estimate=pred["mean"],
                material=material,expense=expense,out=out,checks=checks,pred=pred["y"],prices=costs,
                count=int((first>=0).sum()+(second>=0).sum()))


def verify(live,z,act,pre,choices,mean):
    n=len(act)
    row=torch.arange(n,device=act.device).repeat_interleave(G)
    key=act.flatten()
    chosen=choices.gather(2,act[:,:,None]).squeeze(-1)
    for name,b in (("pair",act),("pre",pre),("choice",chosen)):
        assert torch.equal(live[name],b),(name,int((live[name]!=b).sum()))
    pairs=dict(read=z["read"][row,key],estimate=mean[row,key],material=z["param"][row,key],
               expense=z["cost"][row,key],out=z["out"][row,key,chosen.flatten()])
    gaps={k:float((v-live[k]).abs().max()) for k,v in pairs.items()}
    assert max(gaps.values())<1.e-5,gaps
    expected=int((act>0).sum()+(act>=7).sum())
    assert expected==live["count"]
    return dict(exact=True,decisions=n*G,measures=expected,delta=gaps,physics=live["checks"].tolist())
