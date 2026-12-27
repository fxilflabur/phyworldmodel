"""Paired evaluations of the three new confirmations. Public controls and state remain immutable."""
import numpy as np
import torch
from import20 import models,timed,C
from train_y20 import load
from parents20 import prior_view,packets
from fork17 import unique,stop,resume
from monitor18 import no_update
from routes20 import receipt,online
from deadline18 import TerminalStream
from generate_r20 import latent
from refine19 import correct,options
from interior19 import default
from actions19 import mount,action
from policy20 import branch
from safe20 import fork
from matched20 import adjusted
from reductions20 import physical,fields,planar,motion_metrics
from design_y20 import ACTIONS,METHODS


def system(p,seed,sealed):
    a=models(p,seed)
    if p in ("A","B"):
        a["refine"]=load(p,seed,sealed)
    return a


def watch(a,p,est,seq,opt):
    w=TerminalStream(a["geom"],a["rig"],a["net"],p,est,a["local"],a["gate"],
                   opt["alarm"],a["refine"],opt["terminal"])
    for item in seq:
        w.frame(item)
    return w.finish()


def motion(a,d,inputs,opt):
    probe,shots=inputs
    p=d["prior"]
    (x,est),stats=timed(lambda:unique(a,p,probe,a["pre"]),64)
    y,common=timed(lambda:no_update(a["geom"],a["net"],p,est).finish(),64)
    values,series={},{}
    logs=dict(sensor=stats,off=receipt(y,common))
    for kind in ("still","kick"):
        first=None
        for label in ("off","online","terminal"):
            key=kind+"_"+label
            if label=="off":
                candidate=y
                active=y["x"].new_zeros(len(x),8)
                extra=np.zeros((32,2))
            else:
                fn=online if label=="online" else watch
                candidate,cost=timed(lambda:fn(a,p,est,shots[kind],opt),64)
                logs[key]=receipt(candidate,cost)
                active=candidate["monitor"][...,0]
                if first is None:
                    first=candidate
                    extra=np.zeros((32,2))
                else:
                    for field in ("x","v"):
                        assert torch.equal(candidate[field][:,:24],first[field][:,:24])
                    assert torch.equal(active[:,:7],first["monitor"][:,:7,0])
                    changed=candidate["terminal"][:,1].bool()
                    assert not (changed&active[:,:-1].bool().any(1)).any()
                    extra=candidate["terminal"].double().cpu().numpy().reshape(32,2,2).mean(1)
            v,names,series[key]=motion_metrics(a["m"],candidate,d,kind,active)
            names=list(names)
            assert len(names)==48 and names[40]==names[15]=="early" and names[-1]=="observed_onset"
            names[15]="premature_breaks"
            cols=names[:-1]+["innovation","proposal"]
            values[key]=np.column_stack((v[:,:-1],extra))
    return dict(values=values,series=series,columns=cols,logs=logs,paths=9,steps=9*160,saved=160,
                layout=(d["shock"][::2,0]//16).cpu().numpy())


def variants(a,geom,p,images,opt):
    m,rig,_=geom
    x,old=latent(a,m,rig,dict(prior=p),images,opt)
    refined=correct(m,p,a["net"],x,old,a["refine"],opt["field"])
    choices=options(m,p,old,refined)
    choices["prior"]=default(m,len(x),opt["prior"],opt["decode"])
    return choices


def integrate(a,geom,p,choices,key,keys):
    m,_,cut=geom
    target,initial,_=mount(m,cut,p,choices["original"],key)
    public={k:torch.cat([v]*len(keys)) for k,v in initial.items()}
    posterior={k:torch.cat([choices[arm][k] for arm in keys]) for k in ("material","absent")}
    y=action(target,public,posterior,a["net"],key)
    n=len(p["x"])
    outputs={name:{k:v if k in ("finite","violations","residual") else v[i*n:(i+1)*n] for k,v in y.items()} for i,name in enumerate(keys)}
    return outputs


def volume(a,geom,d,pics,opt):
    m,_,cut=geom
    p=d["prior"]
    choices,ts=timed(lambda:variants(a,geom,p,pics,opt),64)
    logs=dict(sensor=ts)
    assert set(choices)==set(METHODS["B"])
    before={k:{q:v.clone() for q,v in t.items()} for k,t in choices.items()}
    blank=all(not s.z.any() and not s.rgb.any() for s in pics)
    if blank:
        for z in choices.values():
            assert all(torch.equal(z[k],v) for k,v in choices["prior"].items())
    values={}
    series={}
    scores={k:{} for k in choices}
    post={}
    for k,z in choices.items():
        post[k],fn=fields(d,z)
    n=0
    for key in ACTIONS:
        selected=("original",) if blank else METHODS["B"]
        target=cut if key=="notch" else m
        bundle,cost=timed(lambda:integrate(a,geom,p,choices,key,selected),64*len(selected))
        n+=len(selected)
        logs[key]=receipt(bundle["original"],cost)
        for arm in choices:
            pred=bundle["original" if blank else arm]
            scores[arm][key],pn,series[arm+"_"+key]=physical(target,pred,d[key])
        del bundle,pred
    for arm,t in choices.items():
        assert all(torch.equal(before[arm][k],v) for k,v in t.items())
        z=scores[arm]
        values[arm]=np.column_stack([post[arm],np.mean([z[k] for k in ACTIONS[1:]],0)]+[z[k] for k in ACTIONS])
    cols=list(fn)+list(pn)+[k+"_"+s for k in ACTIONS for s in pn]
    return dict(values=values,series=series,columns=cols,logs=logs,paths=n,steps=n*160,saved=(25-n)*160,
                layout=np.full(32,len(m.core),dtype=int))


def plate(mdl,d,opt):
    view=prior_view(d)
    m=mdl[0]
    values,series,logs={},{},{}
    for mode in ("X","XB"):
        seq=packets(m,d,mode=="XB")
        anchor,cost=timed(lambda:stop(mdl,view,seq),64)
        logs[mode+"_prefix"]=cost
        reference=None
        for name in ("LATCH","prev","first","protected","alternate"):
            key=mode+"_"+name
            def predict():
                if name in ("protected","alternate"):
                    paired=(name=="protected")==(opt["chosen"]=="paired")
                    if paired:
                        return adjusted(anchor,mdl[-1],opt["paired"],reference)
                    return fork(anchor,mdl[-1],opt["dynamic"])
                if name=="first":
                    return branch(anchor,mdl[-1],opt["plane"])
                return resume(mdl,anchor,name if name=="LATCH" else "kv",opt["old"])
            y,t=timed(predict,64)
            logs[key]=receipt(y,t)
            if name=="LATCH":
                reference={u:y[u] for u in ("post_loss","post_force")}
            if name in ("protected","alternate"):
                spent=y["allowance"]
                logs[key].update(max_gap=float((spent[...,0]-spent[...,1]).max()),issued=spent.mean((0,1)).tolist(),
                    final=spent[:,-1].mean(0).tolist())
            values[key],cols,series[key]=planar(m,y,d)
            del y
        assert anchor.frame==48 and not anchor.record and not anchor.updates
    return dict(values=values,series=series,columns=cols,logs=logs,paths=10,steps=768,saved=512,
                layout=d["mode"].cpu().numpy())
