"""Prediction leaves. Scores read reference outcomes only after each independent transition."""
import numpy as np
import torch
from gate32 import R,read,digest
from parents20 import C,RVJ,solid,components,previous,network,packets,prior_view,timed
from learn20 import load
from families20 import geometry,frames,probe_images
from volume13 import DATES
from fork17 import unique,stop,resume
from trust17 import Adaptive
from monitor18 import predicted,Online
from agreement18 import prefix_call
from actions19 import action,mount
from interior19 import estimate
from inverse16 import decode
from grid19 import observe
from pack20 import BRANCHES,combined,sequential,hypotheses
from mechanics20 import run_volume
from focus20 import focus
from ledger20 import protect
from event20 import timely
from consistency20 import supplemental
from reconcile20 import reconcile
from policy20 import branch
from testplane20 import sheet_model
from layout20 import A_ARMS,P_ARMS,B_ARMS,METHODS,ACTIONS
from reductions20 import fields,physical,planar,volume,motion_metrics


def load_models(part,seed,official=False):
    if part=="A":
        mdl,opt=components(seed)
        mdl.update(old=previous(15,seed),local=network(15,seed,"node"),gate=load("A",seed,official),pre=opt)
        return mdl
    if part=="B":
        b=read(RVJ/"records/strategy.json")
        core,_=components(seed)
        return dict(net=solid(seed),field=load("B",seed,official),hazard=load("V",seed,official),evidence=load("E",seed,official),
                    old=core["inverse"],prior=core["prior"],enhanced=previous(16,seed),
                    aug={k:torch.tensor(v,device="cuda",dtype=torch.float32) for k,v in b["prior"].items()})
    return sheet_model(seed,official)


def receipt(y,cost):
    assert not y["violations"].any() and y["finite"]
    return dict(**cost,residual=float(y["residual"].max()),finite=True)


def old_method(a,p,est,seq,opt):
    w=Adaptive(a["geom"],a["rig"],a["net"],p,est,a["local"],a["old"],opt["old"]["15"])
    for packet in seq:
        w.frame(packet)
    return w.finish()


def online(a,p,est,seq,opt,method="learned",plan=None):
    w=Online(a["geom"],a["rig"],a["net"],p,est,a["local"],a["gate"],opt["alarm"],method,preset=plan)
    for packet in seq:
        w.frame(packet)
    return w.finish()


def motion(a,d,inputs,opt):
    p=d["prior"]
    probe,shots=inputs
    (signal,est),sense=timed(lambda:unique(a,p,probe,a["pre"]),64)
    prior,common=timed(lambda:predicted(a["geom"],a["rig"],a["net"],p,est,shots),64)
    baseline,features=prior
    logs=dict(sensor=sense,off=receipt(baseline,common))
    n=1
    values,series={},{}
    for kind in ("still","kick"):
        z=features[kind]
        seq=shots[kind]
        blank=torch.zeros((len(z),8),device=z.device,dtype=torch.bool)
        seen=[]
        for key in A_ARMS:
            label=kind+"_"+key
            if key=="off":
                y,trigger=baseline,blank
            elif key=="fixed":
                y,cost=timed(lambda:old_method(a,p,est,seq,opt),64)
                trigger=y["active"][:,None]&(z.new_tensor(DATES)[None]>=44)
                logs[label]=receipt(y,cost)
                n+=1
            elif key=="online":
                # This arm executes the live shadow and correction streams as packets arrive.
                y,cost=timed(lambda:online(a,p,est,seq,opt),64)
                trigger=y["monitor"][...,0].bool()
                logs[label]=receipt(y,cost)
                n+=2
            else:
                # Counterfactual controls may share identical clocks, never a true event label.
                pre=prefix_call(a["gate"],z,opt["alarm"],key)
                trigger=pre[0]
                same=next(((k,outcome) for k,mask,outcome in seen if torch.equal(mask,trigger)),None)
                if same is not None:
                    other,y=same
                    logs[label]=dict(reuse=other)
                else:
                    y,cost=timed(lambda:online(a,p,est,seq,opt,key,pre),64)
                    logs[label]=receipt(y,cost)
                    n+=1
            v,cols,curve=motion_metrics(a["m"],y,d,kind,trigger)
            values[label]=v
            series[label]=curve
            if key!="fixed":
                seen.append((label,trigger,y))
        del seen
    assert set(METHODS["A"])==set(values)
    return dict(values=values,columns=cols,series=series,logs=logs,forward=n,steps=160*n,saved=160*(17-n),
                code=(d["shock"][::2,0]//16).cpu().numpy())


def delayed(mode,m,p,estimate,net,key,hazard,params):
    if mode=="residual":
        return reconcile(m,p,estimate,net,key,hazard,params)
    if mode=="timely":
        return timely(m,p,estimate,net,key,hazard,params)
    if mode=="initial":
        return run_volume(m,p,estimate,net,key,hazard,params)
    if mode=="focus":
        return focus(m,p,estimate,net,key,hazard,params)
    if mode=="reserve":
        return protect(m,p,estimate,net,key,hazard,params)
    raise ValueError(mode)


def internal(a,geom,d,sensor,opt):
    m,rig,cut=geom
    p=d["prior"]
    def encode():
        x=observe(m,rig,p,a["net"],sensor,True)
        return x,estimate(m,a["field"],x,p,opt["prior"],opt["decode"])
    (x,est),time=timed(encode,64)
    check,extra_time=timed(lambda:supplemental(m,p,a["net"],x,est,a["evidence"]),64)
    est["uncertain"]=check
    snap={k:v.clone() for k,v in est.items()}
    probes=hypotheses(m,p,{k:est[k] for k in ("material","sd","absent","prob")},opt)
    logs=dict(sensor=time)
    if "uncertain" in est:
        logs["evidence"]=extra_time
    values,series={},{}
    post={}
    inv,phys={},{}
    extra={}
    extra["post"],_=fields(d,dict(est,prob=check,absent=check>=opt["decode"][1]))
    n=0
    for name,v in probes.items():
        inv[name],tn=fields(d,v)
        phys[name]={}
    phys["oracle"]={}
    n_hyp=1 if not x[...,3].gt(0.).any() else 3
    if n_hyp==1:
        assert torch.equal(est["uncertain"],est["prob"])
        assert all(torch.equal(v[k],est[k]) for v in probes.values() for k in v)
    if m.shape==(6,5,5):
        for which in ("old","enhanced"):
            enhanced=which=="enhanced"
            legacy=decode(a[which],x,a["aug"] if enhanced else a["prior"],
                          opt["old"]["enhanced" if enhanced else "16"])
            score,_=fields(d,legacy)
            extra[which]=score
    forecast=combined if opt["merge"] else sequential
    for key in ACTIONS:
        active=("field",) if n_hyp==1 else BRANCHES
        g,initial,copy=mount(m,cut,p,est,key)
        assert copy is est
        branch_set,elapsed=timed(lambda:forecast(m,cut,p,probes,a["net"],key,active),64*n_hyp)
        logs[key]=dict(**elapsed,finite=True,residual=max(float(y["residual"].max()) for y in branch_set.values()))
        n+=n_hyp
        if n_hyp==1:
            for name in ("prior","paired"):
                branch_set[name]=branch_set["field"]
        for name,y in branch_set.items():
            assert y["finite"] and not y["violations"].any()
            phys[name][key],pn,series[name+"_"+key]=physical(g,y,d[key])
        if key in ("strike","notch"):
            code=key+"_direct"
            values[code],vn,series[code]=volume(g,branch_set["field"],d[key])
            del branch_set,y
            config=opt["volume"][1] if opt["volume"][0]=="residual" else opt["residual"]
            for version,mode,params in (("initial","initial",opt["first_volume"]),("joint",*opt["volume"]),
                                        ("native","residual",config)):
                code=key+"_"+version
                # Same priority, activation and spending formula, with original probabilities.
                view=dict(est,uncertain=est["prob"]) if version=="native" else est
                y,cost=timed(lambda:delayed(mode,g,initial,view,a["net"],key,a["hazard"],params),64)
                logs[code]=receipt(y,cost)
                values[code],vn,series[code]=volume(g,y,d[key])
                spent=y["budget"]
                logs[code]["excess"]=float((spent[...,0]-spent[...,1]).max())
                n+=1
                del y
        else:
            del branch_set,y
        assert all(torch.equal(v,snap[k]) for k,v in est.items())
    # Isolated true-interior diagnostics are executed strictly after all inferred branches.
    truth=dict(material=d["field"],absent=d["gap"],sd=torch.full_like(d["field"],.01),prob=d["gap"].float())
    inv["oracle"],_=fields(d,truth)
    for key in ACTIONS:
        g,q,tr=mount(m,cut,p,truth,key)
        y,cost=timed(lambda:action(g,q,tr,a["net"],key),64)
        logs[key+"_oracle"]=receipt(y,cost)
        phys["oracle"][key],_,series["oracle_"+key]=physical(g,y,d[key])
        n+=1
        del y
    for name in B_ARMS:
        stats=phys[name]
        # Pooled outcome of four new controls. Normal impact remains a separate anchor.
        z=np.mean([stats[k] for k in ACTIONS[1:]],0)
        values[name]=np.column_stack([inv[name],z]+[stats[k] for k in ACTIONS])
    assert set(values)==set(METHODS["V"]+METHODS["B"])
    names=list(tn)+list(pn)+[k+"_"+col for k in ACTIONS for col in pn]
    assert len(names)==len(set(names))
    assert all(torch.equal(v,snap[k]) for k,v in est.items())
    return dict(values=values,columns=names,vnames=vn,series=series,logs=logs,forward=n,steps=160*n,
             extra=extra,saved=(26-n)*160,code=np.full(32,len(m.core),dtype=int))


def plane_control(query,setting):
    mode,slope,b,c,h,k,drift=setting
    if query=="prior":
        return ("prior",slope,b,c,h,k,drift)
    if query=="fixed":
        return ("student",2.,.71,.71,.0,8,.0)
    if query!="new":
        raise ValueError(query)
    return setting


def plane(model,d,opt):
    m=model[0]
    view=prior_view(d)
    logs={}
    values,history={},{}
    for typ in ("X","XB"):
        seq=packets(m,d,typ=="XB")
        base,cost=timed(lambda:stop(model,view,seq),64)
        logs[typ+"_prefix"]=cost
        for variant in P_ARMS:
            name=typ+"_"+variant
            if variant in ("LATCH","prev"):
                method="LATCH" if variant=="LATCH" else "kv"
                y,t=timed(lambda:resume(model,base,method,opt["old"]),64)
            else:
                setting=plane_control(variant,opt["plane"])
                y,t=timed(lambda:branch(base,model[-1],setting),64)
            logs[name]=receipt(y,t)
            if "allowance" in y:
                z=y["allowance"]
                logs[name].update(excess=float((z[...,0]-z[...,1]).max()),cost=z.mean((0,1)).tolist())
            values[name],cols,history[name]=planar(m,y,d)
            del y
        assert base.frame==48 and not base.record and not base.updates
    n=len(values)
    return dict(values=values,columns=cols,series=history,logs=logs,forward=n,steps=64*(n+2),saved=64*(n-2),
                code=d["mode"].cpu().numpy())
