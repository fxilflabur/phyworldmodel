"""Autonomous test loops. The evaluator, never the model, reads reference arrays after prediction."""
import time
import torch
import numpy as np
from gate32 import read,digest,W,R,S
from base14 import C,packets,prior_view,build,advance,elapsed,timed,prior2,solid,strict,POLICY
from audit14 import Gain,learned
from belief14 import bank,evidence,pick
from memory11 import propagate
from select11 import run as selective
from restore12 import rollout12
from trial8r import networks
from state8 import rollout
from optical9 import simulate
from cache14 import captured,jpeg
from scenes13 import generate3,Mesh3
from volume13 import Chamber,expand,DATES,hypotheses
from observer13 import predict
from rig13 import Rig,take_images
from metrics14 import score11,score12,score13,score14,cost
from plan14 import ARMS,EXP,assignment,SOURCES
from confirm14 import fetch,camera,sealed,image_hash


def system(stage,seed,opt,locked):
    before=C.now()
    if stage<13:
        m,base,methods=build(seed)
        entry=methods["HR"]
        if stage==11:
            nets=learned(11,seed,locked=locked)
        else:
            nets=(networks(seed),{v:learned(12,seed,v,locked) for v in ("V","VD")})
        result=m,base,entry,nets
    else:
        m=Mesh3("cuda")
        rig=Rig(m)
        net=solid(seed)
        sensor=Gain(learned(13,seed,locked=locked),opt["velocity"])
        belief=learned(14,seed,locked=locked) if stage==14 else None
        result=rig,net,sensor,belief
    return result,C.now()-before


def audit(y):
    assert y["finite"] and not y["violations"].any()
    return dict(finite=True,residual=float(y["residual"].max()),violations=int(y["violations"].sum()))


def warm(stage,models,d,extra,opt):
    if stage<13:
        m,base,entry,nets=models
        view=prior_view(d)
        if stage==11:
            return selective(m,base,entry,view,packets(m,d,True),nets,opt["selective"])
        return rollout12(m,base,entry,view,extra[1],nets[1]["VD"],"VD","gate",opt["VD"])
    rig,net,sensor,belief=models
    if stage==13:
        return predict(rig,net,sensor,d["public"],extra)
    return bank(rig,net,d["public"],extra,belief,opt["learned"])[0]


def order(stage,seed,no):
    values=ARMS[stage]
    i=(seed-101+3*no)%len(values)
    labels=values[i:]+values[:i]
    return labels if (seed+no)%2 else labels[::-1]


def two(stage,models,d,extra,opt,seed,no):
    m,base,entry,nets=models
    view=prior_view(d)
    if stage==11:
        seq={k:packets(m,d,k=="XB") for k in ("X","XB")}
    results={}
    curves={}
    logs={}
    anchors={}
    for label in order(stage,seed,no):
        mode,path=label.split("_")
        if stage==11:
            args=(m,base,entry,view,seq[mode])
            if path=="HR":
                call=lambda:rollout(*args,"HR",(.29,.32))
            elif path=="LATCH":
                call=lambda:advance(*args,POLICY,True)
            elif path=="selective":
                call=lambda:selective(*args,nets,opt["selective"])
            else:
                call=lambda:propagate(*args,nets,opt["memory"],rule=path=="rule",static=path=="current")
        else:
            clear,lossy,mask=extra
            frames=clear if path in ("clear","restored") else lossy
            if path in ("clear","jpeg"):
                call=lambda:simulate(m,base,entry,view,frames,nets[0][mode],mode)
            else:
                kind=path if path in ("gauss","net") else "gate"
                call=lambda:rollout12(m,base,entry,view,frames,nets[1][mode],mode,kind,opt[mode])
        y,perf=elapsed(call)
        tic=C.now()
        physics=audit(y)
        if stage==11:
            values,names=score11(y,d)
            if path!="HR":
                if mode not in anchors:
                    anchors[mode]=(y["x"][:,:17].clone(),y["v"][:,:17].clone())
                assert torch.equal(y["x"][:,:17],anchors[mode][0]) and torch.equal(y["v"][:,:17],anchors[mode][1])
                assert not (y["cause"]==3).any()
            if path in ("current","dense","selective"):
                assert y["dynamic"].shape[1]==8 and torch.isfinite(y["dynamic"]).all()
        else:
            values,names=score12(y,d,mask,mode)
        assert y["x"].shape[:2]==(64,33) and len(y["logs"])==4
        curves[label]=(y["x"]-d["x"][:,32:]).norm(dim=-1).mean(-1).cpu().numpy()
        results[label]=values
        logs[label]={**perf,**physics,"post_s":C.now()-tic}
        del y
    return dict(values=results,names=names,curves=curves,times=logs,layout=d["mode"].cpu().numpy())


def ideal(rig,net,d):
    # Labeled diagnostic only. Never available to non-oracle arms.
    w=Chamber(rig.mesh,dict(d["public"],v=d["truth"]["v"][:,0]),net)
    w.advance(32)
    recorded=w.frames[32]
    w.assimilate(torch.zeros_like(w.x),d["kick"])
    w.frames[32]=recorded
    return w.finish()


def three(models,d,frames,opt,seed,no):
    rig,net,sensor,_=models
    values={}
    times={}
    curves={}
    history={}
    for key in order(13,seed,no):
        if key=="ideal":
            call=lambda:ideal(rig,net,d)
        else:
            call=lambda:predict(rig,net,sensor,d["public"],frames,key,alpha=opt["fixed"][0],beta=opt["fixed"][1])
        y,z=elapsed(call)
        tic=C.now()
        values[key],names=score13(y,d["truth"])
        if key in ("open","log","multi","single","fixed","early"):
            history[key]=(y["x"],y["first"],y["hit"],y["impulse"])
        if key not in ("open","log","ideal"):
            assert y["visits"]==list(DATES[:3] if key=="early" else DATES)
            assert y["jumps"].size(1)==len(y["visits"])
        curves[key]=(y["x"]-d["truth"]["x"]).norm(dim=-1).mean(-1).cpu().numpy()
        times[key]={**z,**audit(y),"post_s":C.now()-tic}
        del y
    assert all(torch.equal(a,b) for a,b in zip(history["open"],history["log"]))
    feedback={}
    for key in ("open","single","fixed","early"):
        a,b=history[key],history["multi"]
        feedback[key]=dict(motion=int((a[0][:,-1]!=b[0][:,-1]).any(-1).any(-1).sum()),
                         impulse=int((a[3]!=b[3]).sum()),different_hit=int((a[2]!=b[2]).sum()),
                         different_breaks=int((a[1]!=b[1]).any(1).sum()))
    return dict(values=values,names=names,times=times,curves=curves,feedback=feedback,layout=d["layout"].cpu().numpy())

def four(models,d,frames,opt,seed,no):
    rig,net,sensor,belief=models
    pub=d["public"]
    biased=dict(pub,v=pub["v"]+d["bias"])
    n=len(pub["x"])*4
    label=torch.arange(4,device=rig.device).repeat(n//4)
    records={}
    times={}
    curves={}
    timeline={}
    def one(name):
        if name=="joint":
            return bank(rig,net,expand(biased,4),frames,belief,opt["learned"],sensor)
        return bank(rig,net,pub if name=="known" else biased,frames,belief,opt["learned"])
    orderbank=["known","biased","joint"]
    shift=(seed+no)%3
    for key in orderbank[shift:]+orderbank[:shift]:
        (y,e),perf=timed(lambda:one(key),n)
        tic=C.now()
        present=key!="joint"
        p=e["learned"].softmax(-1)
        rule=(e["explicit"]/opt["explicit"]).softmax(-1)
        assert torch.isfinite(p).all() and torch.isfinite(rule).all()
        assert (p[:,0]-.25).abs().max()<.0001
        if key=="joint":
            assert y["visits"]==list(DATES)
        variants={"known":{"prior":torch.full_like(p[:,-1],.25),"explicit":rule[:,-1],"learned":p[:,-1],
                           "oracle":torch.nn.functional.one_hot(label,4).float(),
                           "at44":p[:,3],"at68":p[:,5]},
                  "biased":{"biased":p[:,-1]},
                  "joint":{"joint":p[:,-1],"joint_explicit":rule[:,-1],
                           "joint_oracle":torch.nn.functional.one_hot(label,4).float()}}[key]
        for arm,prob in variants.items():
            # Probabilities are frozen before all post-stop comparisons.
            r=pick(y,prob.argmax(-1),present)
            result,names=score14(r,d["truth"],prob,label)
            records[arm]=result.reshape(n//4,4,-1).mean(1)
            dist=(r["x"]-d["truth"]["x"]).norm(dim=-1).mean(-1)
            curves[arm]=dist.reshape(n//4,4,-1).double().mean(1).cpu().numpy()
        def track(prob):
            a,b=prob[...,2]+prob[...,3],prob[...,1]+prob[...,3]
            x=torch.stack(((a-(label//2)[:,None]).square(),(b-(label%2)[:,None]).square(),
                           (prob.argmax(-1)==label[:,None]).float(),prob.amax(-1)),2)
            return x.reshape(n//4,4,8,4).mean(1).cpu().numpy()
        timeline[key]=track(p)
        timeline[key+"_explicit"]=track(rule)
        times[key]=dict(**perf,**audit(y),worlds=len(y["x"]),post_s=C.now()-tic)
        del y,e
    return dict(values=records,names=names,times=times,curves=curves,timeline=timeline,layout=d["layout"].cpu().numpy())


def evaluate(stage,models,d,extra,opt,seed,no):
    if stage<=12:
        result=two(stage,models,d,extra,opt,seed,no)
    elif stage==13:
        result=three(models,d,extra,opt,seed,no)
    else:
        result=four(models,d,extra,opt,seed,no)
    assert set(result["values"])==set(ARMS[stage])
    for k,v in result["values"].items():
        assert len(v)==len(result["layout"]) and np.isfinite(v).all()
        np.testing.assert_allclose(v[:,0],result["curves"][k][:,-1],atol=1.e-9)
    return result


@torch.no_grad()
def practice(stage,seed):
    assert not (R/"lock.json").exists()
    strict()
    opt=dict(read(R/"strategy.json")["settings"],selective=read(R/"sparse.json")["settings"])
    models,setup=system(stage,seed,opt,False)
    if stage<=12:
        d=prior2("dev")
        extra=None
        if stage==12:
            frames,mask=captured(d["x"],2026131224)
            extra=frames,jpeg(frames,65)[0],mask
    else:
        m=models[0].mesh
        d=generate3(m,stage,"dev",0,16 if stage==14 else 64)
        extra=take_images(models[0],d["truth"],stage,"dev",0)
        if stage==14:
            again=take_images(models[0],d["truth"],stage,"dev",0)
            assert image_hash(extra)==image_hash(again)
            del again
    warm(stage,models,d,extra,opt)
    info=evaluate(stage,models,d,extra,opt,seed,0)
    vals={k:cost(v,info["names"]) for k,v in info["values"].items()}
    if stage==14:
        for k,v in info["values"].items():
            row=dict(zip(info["names"],v.mean(0)))
            vals[k].update({m:float(row[m]) for m in ("joint","material","link")})
    n=sum(r.get("worlds",r["n"]) for r in info["times"].values())
    return dict(stage=stage,seed=seed,setup=setup,status="PASS",source="dev",paths=vals,
                times=info["times"],feedback=info.get("feedback",{}),work_units=n)


@torch.no_grad()
def score(stage,index):
    strict()
    opt=sealed()["settings"]
    seed,blocks=assignment(stage,index)
    start=C.now()
    models,setup=system(stage,seed,opt,True)
    warmup=0.
    rows=[]
    perf=[]
    n=0
    for order_id,j in enumerate(blocks):
        stamp=C.now()
        key=11 if stage==12 else stage
        group,offset=SOURCES[key][j]
        d=fetch(key,j)
        read_s=C.now()-stamp
        a=C.now()
        h="none"
        if stage>=13:
            extra=take_images(models[0],d["truth"],stage,group,j)
            h=image_hash(extra)
            assert h==read(R/f"new/source{stage}_{j}.json")["result"]["sensor"]
        elif stage==12:
            extra=camera(j)
            h=read(R/f"new/source11_{j}.json")["result"]["sensor"]
        else:
            extra=None
        sensor_s=C.now()-a
        if not order_id:
            a=C.now()
            warm(stage,models,d,extra,opt)
            warmup=C.now()-a
        item=evaluate(stage,models,d,extra,opt,seed,j)
        n+=sum(r.get("worlds",r["n"]) for r in item["times"].values())
        perf.append(dict(group=group,offset=offset,batch=j,read_s=read_s,sensor_s=sensor_s,input_hash=h,
                       paths=item["times"],feedback=item.get("feedback",{}),wall_s=C.now()-stamp))
        rows.append(item)
        print("FUSION",stage,seed,j,round(perf[-1]["wall_s"],3),flush=True)
        del d,extra
    dest=S/f"stats/s{stage}_{index}.npz"
    output={"layout":np.concatenate([r["layout"] for r in rows]),"columns":np.array(rows[0]["names"])}
    for block,prefix in (("values",""),("curves","curve_"),("timeline","time_")):
        for key in rows[0].get(block,{}):
            output[prefix+key]=np.concatenate([r[block][key] for r in rows])
    with dest.open("xb") as f:
        np.savez_compressed(f,**output)
    assert n==64*len(blocks)*(6 if stage==14 else len(ARMS[stage]))
    return dict(stage=stage,index=index,seed=seed,blocks=blocks,logs=perf,work_units=n,scored_steps=n*EXP[stage],
                setup=setup,warmup=warmup,seconds=C.now()-start,name=dest.name,sha=digest(dest),
                panel=digest(R/"panel.json"))
