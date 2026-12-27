"""Run all predeclared controls with identical physical inputs. No stored test state is used for training."""
import numpy as np
import torch
from gate32 import R,W,S,read,digest
from origin17 import SEEDS,C,solid,motion,Mesh3,strict,prior2,packets,prior_view,build,timed,check
from calibrate14 import network
from rig13 import Rig
from volume13 import masks
from observer13 import predict
from adjust14 import Engagement
from train17 import load
from select17 import priors,sheet
from families import make15,make16
from local15 import run15
from matter16 import Interior
from inverse16 import candidate,decode,forecast16
from support17 import run17,MODES
from probe16 import observe16,assay
from lock17 import inputs,fetch,sealed
from plan17 import ARMS,STEPS,SOURCES,assignment
from fork17 import stop,resume,unique
from metrics17 import stat15,stat16,force17,means,vdist


def system(stage,seed,locked):
    model=lambda s,mode=None:load(s,seed,mode,locked)
    if stage==17:
        m,core,methods=build(seed)
        z={k:model(17,k) for k in MODES}
        z["old"]=network(11,seed)
        return m,core,methods["HR"],z
    m=Mesh3("cuda")
    rig=Rig(m)
    result=dict(m=m,rig=rig,geom=Interior(m),net=solid(seed),body=motion(seed),local=model(15))
    if stage==16:
        result.update(inverse=model(16),prior=priors())
    return result


def options():
    x=read(R/"strategy.json")["settings"]
    z=dict(x,coarse=x["17"])
    z["17"]=read(R/"price.json")["settings"]
    return z


def order(stage,seed,j):
    arms=ARMS[stage]
    shift=(seed-101+j*3)%len(arms)
    z=arms[shift:]+arms[:shift]
    return z if (seed+j)%2 else z[::-1]


def call15(model,d,views,k,opt):
    m,rig,net,body=model["m"],model["rig"],model["net"],model["body"]
    if k=="contact":
        return predict(rig,net,Engagement(body,(.60,.60,1.,1.)),d["prior"],views)
    head=model["local"]
    if k=="point":
        head=lambda x,v,mask:model["local"](x,v,torch.zeros_like(mask))
    return run15(rig,net,body,head,d["prior"],views,k,opt["15"].get(k,opt["15"]["local"]))


def record(y,fn_time):
    assert not y["violations"].any() and y["finite"]
    return dict(**fn_time,residual=float(y["residual"].max()),violations=0,finite=True)


def evaluate15(model,d,views,opt,seed,no):
    results={}
    curve={}
    shape={}
    logs={}
    samples={}
    for k in order(15,seed,no):
        y,a=timed(lambda:call15(model,d,views,k,opt),64)
        start=C.now()
        log=record(y,a)
        if k=="contact":
            y["local"]=torch.zeros(64,8,186,6,device=y["x"].device)
        if k in ("body","log","local"):
            samples[k]=tuple(y[name] for name in ("x","v","first","impulse","hit"))
        vals,cols,theta=stat15(model["m"],y,d)
        results[k]=vals
        curve[k]=vdist(y["x"],d["truth"]["x"]).cpu().numpy()
        shape[k]=theta
        logs[k]=dict(**log,post_s=C.now()-start)
        del y
    a,b=samples["body"],samples["local"]
    assert all(torch.equal(x,y) for x,y in zip(a,samples["log"]))
    assert torch.equal(a[0][:,:11],b[0][:,:11])
    feedback=dict(log_match=True,prefix=True,changed=int((a[0][:,-1]!=b[0][:,-1]).any(-1).any(-1).sum()),
                  breaks=int((a[2]!=b[2]).any(1).sum()),impulse=int((a[3]!=b[3]).sum()),onset=int((a[4]!=b[4]).sum()))
    return dict(values=results,curve=curve,extra=shape,logs=logs,names=cols,feedback=feedback)


def infer(model,prior,images,opt):
    signals=observe16(model["geom"],model["rig"],prior,model["net"],images)
    estimated=decode(model["inverse"],signals,model["prior"],opt["16"])
    return signals,estimated


def select16(model,public,signals,estimated,opt,k):
    if k=="single":
        x=signals.clone()
        x[:,:,1:]=0.
        return decode(model["inverse"],x,model["prior"],opt["16"])
    q=candidate(estimated,model["prior"],public,k,opt["16"])
    if k=="template":
        # Restrict to four old templates without consulting the true identity.
        _,_,seam=masks(model["m"])
        gap=seam[model["geom"].edges]
        hard=(q["material"].mean(1,keepdim=True)>.5).float()
        crossing=q["prob"][:,gap].mean(1,keepdim=True)
        p=crossing*gap[None]
        q=dict(material=hard.expand_as(q["material"]),sd=q["sd"],prob=p,absent=p>=.50)
    if k=="intact":
        q=dict(material=torch.full_like(q["material"],.50),sd=model["prior"]["sd"].expand_as(q["sd"]),
               prob=torch.zeros_like(q["prob"]),absent=torch.zeros_like(q["absent"]))
    return q


def call16(model,public,chosen,frames,opt):
    return forecast16(model["geom"],model["net"],public,chosen,frames,model["rig"],
                      model["body"],model["local"],opt["15"]["local"])


def evaluate16(model,d,images,opt,seed,no):
    probe,frames=images
    public=d["prior"]
    # All inversion outputs are fixed before the very first impact is advanced.
    method=unique if opt.get("share16",False) else infer
    (signals,estimate),initial=timed(lambda:method(model,public,probe,opt),64)
    choices={k:select16(model,public,signals,estimate,opt,k) for k in ARMS[16] if k!="oracle"}
    truth=d["truth"]
    choices["oracle"]=dict(material=d["material"],absent=d["gap"],prob=d["gap"].float(),
                            sd=torch.full_like(d["material"],.01))
    if not signals[...,3].any():
        assert torch.equal(choices["field"]["material"],choices["prior"]["material"])
        assert torch.equal(choices["field"]["prob"],choices["prior"]["prob"])
    results={}
    curves={}
    logs={}
    feedback={}
    for k in order(16,seed,no):
        use=frames if k in ("joint","prior_live") else None
        item=choices[k]
        y,a=timed(lambda:call16(model,public,item,use,opt),64)
        start=C.now()
        log=record(y,a)
        assert torch.equal((y["first"][:,model["geom"].edges]==0),item["absent"])
        result,names=stat16(y,d,item)
        results[k]=result
        curves[k]=vdist(y["x"],truth["x"]).double().reshape(-1,2,41).mean(1).cpu().numpy()
        logs[k]=dict(**log,post_s=C.now()-start)
        del y
    features=signals[...,3].gt(0.).float().mean((1,2,3))
    feedback.update(nominal=initial,received=float(features.mean()),pairs=len(features)//2)
    return dict(values=results,curve=curves,extra={},logs=logs,names=names,feedback=feedback)


def call17(model,view,seq,k,opt):
    m,base,entry,net=model
    arm="kv" if k=="coarse" else k
    name="old" if k in ("force","dense") else "kv" if k in ("swapped","coarse") else k
    return run17(m,base,entry,view,seq,arm,net.get(name),opt["coarse"] if k=="coarse" else opt["17"])


def evaluate17(model,d,opt,seed,no):
    m=model[0]
    view=prior_view(d)
    series={k:packets(m,d,k=="XB") for k in ("X","XB")}
    results={}
    curves={}
    logs={}
    extra={}
    anchors={}
    budget={}
    shared=opt.get("share17",False)
    checkpoints={}
    if shared:
        for mode,seq in series.items():
            checkpoints[mode],budget["prefix_"+mode]=timed(lambda:stop(model,view,seq),64)
    for key in order(17,seed,no):
        mode,k=key.split("_")
        if shared and k!="HR":
            y,a=timed(lambda:resume(model,checkpoints[mode],k,opt),64)
        else:
            y,a=timed(lambda:call17(model,view,series[mode],k,opt),64)
        start=C.now()
        log=record(y,a)
        if k!="HR":
            if mode not in anchors:
                anchors[mode]=[y[name][:,:17].clone() for name in ("x","v")]
            assert all(torch.equal(y[name][:,:17],target) for name,target in zip(("x","v"),anchors[mode]))
            assert not (y["cause"]==3).any()
        if "budget" in y:
            z=y["budget"]
            budget[key]=dict(excess=float((z[...,0]-z[...,2]).max()),mean=z.double().mean((0,1)).tolist())
        v,names,q=force17(m,y,d)
        results[key]=v
        extra[key]=q
        curves[key]=vdist(y["x"],d["x"][:,32:]).cpu().numpy()
        logs[key]=dict(**log,post_s=C.now()-start)
        del y
    return dict(values=results,curve=curves,extra=extra,names=names,logs=logs,feedback=budget)

def warmup(stage,model,d,views,opt):
    if stage==15:
        call15(model,d,views,"local",opt)
    if stage==16:
        probe,frames=views
        signals,item=infer(model,d["prior"],probe,opt)
        call16(model,d["prior"],item,frames,opt)
    if stage==17:
        call17(model,prior_view(d),packets(model[0],d,True),"kv",opt)


def paths(stage,model,d,images,opt,seed,j):
    if stage==15:
        info=evaluate15(model,d,images,opt,seed,j)
    elif stage==16:
        info=evaluate16(model,d,images,opt,seed,j)
    else:
        info=evaluate17(model,d,opt,seed,j)
    assert set(info["logs"])==set(ARMS[stage])
    for k,v in info["values"].items():
        assert np.isfinite(v).all() and np.isfinite(info["curve"][k]).all()
        np.testing.assert_allclose(v[:,0],info["curve"][k][:,-1],atol=1e-9)
    return info


@torch.no_grad()
def evaluate(stage,index):
    strict()
    config=sealed()["policy"]
    seed,batches=assignment(stage,index)
    tick=C.now()
    model=system(stage,seed,True)
    init=C.now()-tick
    entries=[]
    reports=[]
    for idx,no in enumerate(batches):
        start=C.now()
        g,i=SOURCES[stage][no]
        d=fetch(stage,no)
        ready=C.now()
        images,h=inputs(stage,d,model.get("rig") if stage!=17 else None,g,i)
        assert h==read(R/f"new/new{stage}_{no}.json")["result"]["source"]
        pre=C.now()
        if not idx:
            warmup(stage,model,d,images,config)
            warm=C.now()-pre
        result=paths(stage,model,d,images,config,seed,no)
        result.update(layout=(d["mode"] if stage==17 else d["layout"]).cpu().numpy())
        entries.append(result)
        reports.append(dict(group=g,batch=no,offset=i,load_s=ready-start,sensor_s=pre-ready,input_hash=h,
                            paths=result["logs"],feedback=result["feedback"],seconds=C.now()-start))
        print("COMPLETE",stage,index,no,round(C.now()-start,3),flush=True)
        del images,d
    payload={"columns":np.array(entries[0]["names"]),"layout":np.concatenate([a["layout"] for a in entries])}
    for code,name in (("values",""),("curve","curve_"),("extra","extra_")):
        for k in entries[0][code]:
            payload[name+k]=np.concatenate([a[code][k] for a in entries])
    dest=S/f"stats/field{stage}_{index}.npz"
    with dest.open("xb") as f:
        np.savez_compressed(f,**payload)
    n=len(batches)*64*len(ARMS[stage])
    skipped=64*64*16*len(batches) if stage==17 and config["share17"] else 0
    return dict(stage=stage,index=index,seed=seed,blocks=batches,logs=reports,work_units=n,
                saved_steps=skipped,scored_steps=n*STEPS[stage]-skipped,
                nominal_probes=(len(batches)*(96 if config["share16"] else 192) if stage==16 else 0),setup=init,warmup=warm,
                seconds=C.now()-tick,name=dest.name,sha=digest(dest),panel=digest(R/"panel.json"))
