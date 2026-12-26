"""Paired FT3 deployment. Targets are only accessible outside the prediction interface."""
from pathlib import Path
import os
from statistics import median
import numpy as np
import torch
import core32 as C
from gate32 import R,S,W,read,digest
from inputs4 import PR,SR
from physics4 import prepare_mesh,inputs
from transformer4 import FullTransformer,FULL,CUTS
from world4 import strict,forecast
from load4 import data,timed,exact
from legacy4 import restore_old,predict_old
from measurex import scene,truth
from controls4 import FT,FS,FW,WS,source_net,reload_control,CONTROL_SEEDS
import holdout4 as panel
from matrix4 import (variants,selector,moment,partition,common_variant,reuse_key,
                     DROP,RETRAIN,SENSORY,OLD,SEEDS,COMPLETE,AUX)


def load_net(seed,base=False):
    if base:
        f=FS/f"models/fit_C_{seed}.pt"
        info=read(FT/f"records/fit/trainC_{seed}.json")["result"]
    else:
        f=WS/f"models/refit_STE_{seed}.pt"
        q=read(FW/f"records/refit/refit_{seed}.json")["result"]
        info=next(r for r in q["runs"] if r["kind"]=="STE")
    assert info["weights"]==digest(f)
    model=FullTransformer("C")
    model.load_state_dict(C.pack(f))
    return model.eval().requires_grad_(False).cuda()


class GraphStep:
    """Candidate accelerator with the same FP32 operations and varying topology."""
    def __init__(self,m,model,access=FULL):
        self.net=model
        self.m=m
        self.access=access
        self.graph=None

    def body(self):
        active=self.args[-1]
        return self.net.transition(self.m,*self.args,self.m.pieces(active),self.access)

    def __call__(self,*args):
        if self.graph is None:
            self.args=[u.clone() for u in args]
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.body()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.result=self.body()
        else:
            for dest,src in zip(self.args,args):
                dest.copy_(src)
        self.graph.replay()
        return self.result


def freeze_damage(obs,at=76):
    """Hide fresh continuous evidence only, keep measured motion and actual historical breaks."""
    assert obs["x"].shape[1]==33
    h=obs["damage"].clone()
    steps=torch.arange(at+4,129,4,device=h.device)
    h[:,at//4+1:]=torch.where(obs["first"][:,None]>steps[None,:,None],h[:,at//4:at//4+1],1.)
    return dict(x=obs["x"],first=obs["first"],damage=h)


@torch.no_grad()
def speed(seed):
    strict()
    assert seed==101
    m=prepare_mesh(C.Mesh())
    net=load_net(seed)
    d=data("dev")
    view=inputs(d,76)
    trial=[]
    for b in (1,64):
        v=tuple({key:t[:b] for key,t in arm.items()} for arm in view)
        stage=GraphStep(m,net)
        prepare=[]
        for op in (None,stage):
            tick=C.now()
            warm=forecast(m,net,*v,76,limit=1.,stop=84,stepper=op)
            prepare.append(C.now()-tick)
            del warm
        samples=[]
        for i in range(3):
            pair=[]
            # Three distinct low-batch sources, matched repetitions on the one B64 group.
            vv=tuple({k:t[i:i+1] for k,t in arm.items()} for arm in view) if b==1 else v
            for op in ((None,stage) if i%2==0 else (stage,None)):
                y,meta=timed(lambda:forecast(m,net,*vv,76,limit=1.,stepper=op))
                pair.append((y,meta))
            if i%2:
                pair.reverse()
            a,t=pair[0]
            z,g=pair[1]
            samples.append(dict(eager=t,graph=g,match=exact(a,z),different=int((a["first"]!=z["first"]).sum()),
                                delta=float((a["x"]-z["x"]).abs().max())))
            del a,z,y,pair
        ratio=median(x["eager"]["seconds"] for x in samples)/median(x["graph"]["seconds"] for x in samples)
        trial.append(dict(batch=b,warm=prepare,reps=samples,speedup=ratio,
                          use_graph=bool(all(x["match"] for x in samples) and ratio>1.02)))
        print("PROFILE",b,ratio,trial[-1]["use_graph"],flush=True)
        del stage,op
        torch.cuda.empty_cache()
    late=inputs(d,128)
    masked=freeze_damage(late[0])
    assert torch.equal(masked["x"],late[0]["x"]) and torch.equal(masked["first"],late[0]["first"])
    assert torch.equal(masked["damage"][:,:20],late[0]["damage"][:,:20])
    # Inject invalid targets and future values before the input adapter.
    bad={k:v.clone() for k,v in d.items()}
    bad["x"][:,77:]=float("nan")
    bad["damage"][:,77:]=float("nan")
    bad["v"].zero_()
    bad["first"][bad["first"]>76]=77
    modified=inputs(bad,76)
    assert all(torch.equal(a[k],z[k]) for a,z in zip(view,modified) for k in a)
    a=forecast(m,net,*view,76,limit=1.,stop=108)
    z=forecast(m,net,*modified,76,limit=1.,stop=108)
    assert exact(a,z)
    # Exercise the actual old snapshot adapter before any independent source exists.
    old=restore_old(m,seed)
    reports={}
    for tag in OLD:
        x,r=timed(lambda:predict_old(m,old,view if moment(tag)==76 else late,tag,stop=moment(tag)+8))
        reports[tag]=r
        del x
    return dict(status="PASS",seed=seed,role="dev",trials=trial,selected=trial[-1]["use_graph"],
                blocked=True,damage_changed=int((masked["damage"]!=late[0]["damage"]).sum()),
                legacy=reports,work_units=(64+1)*6)


def load_all(m,seed,aux):
    old=restore_old(m,seed)
    models={"full":load_net(seed),"base":load_net(seed,True)}
    conf={"full":read(FW/f"records/refit-eval/devSTE_{seed}.json")["result"]["controls"],
          "base":read(FT/f"records/fit-eval/validateC_{seed}.json")["result"]["controls"]}
    access={"full":FULL,"base":FULL}
    if aux:
        for tag in ("now","self"):
            models[tag],access[tag],_=reload_control(tag,seed)
            conf[tag]=read(R/f"controls-eval/val{tag}_{seed}.json")["result"]["controls"]
    return old,models,conf,access


def choices(models,conf,access,key,old):
    at=moment(key)
    branch=selector(key)
    if branch=="legacy":
        return None,None,None,old[1]["scale"] if key!="hybrid32" else None
    opt=conf[branch][str(at)]
    view=CUTS[DROP[key]] if key in DROP else access[branch]
    return models[branch],view,1. if common_variant(key) else opt["limit"],opt["scale"]


def execute(m,old,views,masked,key,args,op,stop=256):
    net,mode,limit,_=args
    at=moment(key)
    v=masked if key==SENSORY else views[at]
    if net is None:
        return predict_old(m,old,v,key,stop)
    return forecast(m,net,*v,at,limit=limit,commit=not key.startswith("ft_record"),access=mode,stepper=op,stop=stop)


def detail(y,d,at):
    # These are score-side statistics, never features for the transition.
    vel=y["v"][:,-1]
    true=d["v"][:,256]
    above=vel.norm(dim=-1)
    target=true.norm(dim=-1)
    dot=(vel*true).sum(-1)/(above*target).clamp_min(1.e-12)
    moving=target>1.e-4
    cosine=(dot.clamp(-1,1)*moving).sum(1)/moving.sum(1).clamp_min(1)
    speed_mae=(above-target).abs().mean(1)
    energy=.5*(above.square().mean(1)-target.square().mean(1))
    return torch.stack([speed_mae,cosine,energy,energy.abs()],1).double().cpu().numpy()


@torch.no_grad()
def evaluate(job):
    strict()
    seed,batches=partition(job)
    start=C.now()
    q=panel.check(False)
    use_graph=read(R/"speed-r1/speed_101.json")["result"]["selected"]
    m=prepare_mesh(C.Mesh())
    has_aux=seed in CONTROL_SEEDS and batches[0]<8
    old,models,config,access=load_all(m,seed,has_aux)
    base_order=variants(seed,batches[0])
    args={k:choices(models,config,access,k,old) for k in base_order}
    reuse={k:reuse_key(k) for k in base_order if common_variant(k) and args[k][2]==args[reuse_key(k)][2]}
    keys=[k for k in base_order if k not in reuse]
    if seed%2:
        keys.reverse()
    callbacks={}
    # Use the exact accelerated implementation only for the same full inference model
    # and mask as the development benchmark. Every other method remains the reference.
    if use_graph:
        callbacks["full"]=GraphStep(m,models["full"])
    def step(k):
        return callbacks.get("full") if selector(k)=="full" and k not in DROP else None
    setup=C.now()-start
    timers=[]
    rows=[]
    warm=0.
    total=0
    for b in batches:
        t0=C.now()
        d=panel.cases(b)
        assert variants(seed,b)==base_order
        views={at:inputs(d,at) for at in (76,128)}
        masked=(freeze_damage(views[128][0]),views[128][1]) if has_aux else None
        ready=C.now()
        if b==batches[0]:
            for k in keys:
                z=execute(m,old,views,masked,k,args[k],step(k),moment(k)+8)
                del z
            warm=C.now()-ready
        values={"mode":d["mode"].cpu().numpy()}
        for at in (76,128):
            values[f"valid{at//4}"]=truth(d,at)[1].cpu().numpy()
        profile={}
        off=(seed-101+b)%len(keys)
        for k in keys[off:]+keys[:off]:
            at=moment(k)
            y,t=timed(lambda:execute(m,old,views,masked,k,args[k],step(k)))
            tick=C.now()
            values[k]=scene(m,y,d,args[k][3],at)
            values[k+"_detail"]=detail(y,d,at)
            t.update(score_s=C.now()-tick,captured=step(k) is not None,
                     read_scale=args[k][3],limit=args[k][2])
            assert t["steps"]==256-at
            total+=t["n"]*t["steps"]
            profile[k]=t
            del y
        for k,source in reuse.items():
            values[k]=values[source]
            values[k+"_detail"]=values[source+"_detail"]
        rows.append(values)
        timers.append(dict(batch=b,offset=b*64,load_s=ready-t0,elapsed_s=C.now()-t0,paths=profile))
        print("PAIRED",job,seed,b,len(keys),round(C.now()-t0,2),flush=True)
        del d,views,masked
    f=S/f"stats/paired_{job}.npz"
    with f.open("xb") as stream:
        np.savez_compressed(stream,**{k:np.concatenate([v[k] for v in rows]) for k in rows[0]})
    return dict(job=job,seed=seed,offsets=batches,methods=base_order,reused=reuse,setup_s=setup,warm_s=warm,
                constraints=has_aux,prepared_controls=config,old_settings=old[1],panel=digest(R/"panel.json"),
                stats_sha=digest(f),n=64*len(batches),work_units=64*len(batches)*len(keys),
                scored_steps=total,elapsed_s=C.now()-start,groups=timers)
