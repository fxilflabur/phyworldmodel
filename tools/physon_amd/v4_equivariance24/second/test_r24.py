"""Post-estimate recalculation vs the same-capacity, same-data single-linearization control."""
import torch
import numpy as np
from env24 import ROOT,SRC,SEEDS,runtime,clock,write,sha,read,save,numpy
from world24 import relabel,move_mass,observe,simulate,restore
from signals24 import basis
from network24 import normalized,make_features,predict
from update24 import materialize,propose,update,reconsider
from compare24 import assay,binary,existing
from metrics24 import evaluate as metrics,differences,exposure
from train24 import load_model
from tasks24 import LOCK
from interior19 import profile
from common import SHAPES

PLAN=dict(base=128,cross=128,trio=128,long=128,tie=64,noise=64,five=64,none=32)
TUNES=(0.,.35,.65,.85,1.,1.15,1.30)
CUTS=(.30,.35,.40,.45,.50,.55,.60)


def tune(version):
    from learn_r24 import batch_data
    app=runtime()
    d=batch_data("expcal")
    geometry=profile([app.app.primary.domain(s)[0] for s in SHAPES[:4]])
    trials=[]
    for seed in SEEDS:
        model=materialize(seed,version)
        rows=[]
        for ix in torch.arange(len(d["q"]),device="cuda").split(256):
            b={k:t[ix] for k,t in d.items()}
            q,g,table,mask=(b[k] for k in ("q","g","materials","mask"))
            graph={k:v[b["shape"]] for k,v in geometry.items()}
            f=lambda k:b[version+"_"+k].float()
            a,r=model(q,g,table,mask,f("node"),f("typed"),f("link"),graph,b["edges"])
            vals=[]
            for gain in TUNES:
                dif=normalized((q+1.e-6).log()+gain*a,mask[:,None],True)-b["prob"]
                val=dif.square().sum(2)+.5*(dif@table).square().sum(2)
                vals.append((val*b["sites"]).sum()/b["sites"].sum())
            for gain in TUNES:
                prob=(g.clamp(.0001,.9999).logit()+gain*r).sigmoid()
                val=(prob-b["absent"].float()).square()
                vals.append((val*b["edges"]).sum()/b["edges"].sum())
            for gain in TUNES:
                prob=(g.clamp(.0001,.9999).logit()+gain*r).sigmoid()
                for cut in CUTS:
                    val=((prob>=cut)!=b["absent"]).float()
                    vals.append((val*b["edges"]).sum()/b["edges"].sum())
            rows.append(torch.stack(vals))
        trials.append(torch.stack(rows).cpu().numpy())
    v=np.stack(trials)
    mean=v.mean((0,1))
    n=len(TUNES)
    k=int(mean[n:2*n].argmin())
    cut=int(mean[2*n:].reshape(n,len(CUTS))[k].argmin())
    pick=[TUNES[int(mean[:n].argmin())],TUNES[k],CUTS[cut]]
    return dict(version=version,options=list(TUNES),thresholds=list(CUTS),trials=v.tolist(),best=pick,summary=pick)


def policy(tag):
    path=ROOT/"records"/tag
    assert read(path/"done.json")["ok"]
    z=[read(path/f"ok-{i:04d}.json")["result"] for i in range(2)]
    assert z[0]["version"]=="residual" and z[1]["version"]=="original"
    return {v["version"]:v["best"] for v in z}


def capture_models(seed,meta=None):
    original=read(ROOT/"private/primary.json")
    return runtime(seed),dict(set=load_model(seed,"set",lock=original),
            residual=materialize(seed,"residual",lock=meta),original=materialize(seed,"original",lock=meta))


def posterior(app,models,cal,m,rig,p,frames,control=True):
    net=app.physics
    signal=observe(m,rig,p,net,frames,True)
    initial=basis(m,p,net,signal)
    first=predict(m,models["set"],make_features(m,p,signal,initial),*cal["set"])
    second=reconsider(m,net,p,signal,first,models["residual"],cal["residual"])
    out=dict(set=first,refined=second)
    if control:
        out["control"]=reconsider(m,net,p,signal,first,models["original"],cal["original"],initial)
        if p["materials"].size(1)==2:
            out["sorted"]=binary(app,m,p,existing(app,m,rig,p,frames),True)
    return out


def score(app,models,cal,inputs,mode,keep=False):
    m,rig,p,frames,truth,perms,reference,err=inputs
    a=posterior(app,models,cal,m,rig,p,frames)
    perm=perms[::2].repeat_interleave(2,0)
    q=relabel(p,perm)
    other=posterior(app,models,cal,m,rig,q,frames,False)["refined"]
    observations={}
    errors=[float(err.max()),float(reference["residual"].max())]
    extra={}
    for k,z in a.items():
        y=simulate(m,p,app.physics,z,record=True,cutpoint=k=="refined")
        observations.update({k+"_"+key:v for key,v in metrics(m,y,reference,p,z,truth).items()})
        observations.update({k+"_"+key:v for key,v in exposure(m,y,reference).items()})
        errors.append(float(y["residual"].max()))
        if k=="refined":
            u=simulate(m,q,app.physics,other,record=True)
            errors.append(float(u["residual"].max()))
            observations.update(differences(m,p,models,z,other,perm,y,u))
            after=restore(m,q,app.physics,dict(z,prob=move_mass(z["prob"],perm)),y["state"])
            observations["resume_x"]=numpy((after["x"]-y["x"][:,21:]).abs().flatten(1).amax(1))
            observations["resume_first"]=numpy((after["first"]!=y["first"]).sum(1))
            errors.append(float(after["residual"].max()))
            del after,u
        if keep:
            extra[k]=dict(x=y["x"],v=y["v"],first=y["first"],**z)
            if k=="refined":
                extra["checkpoint"]=y["state"]
                extra["alternate"]=other
        del y
    if mode=="none":
        assert all(torch.equal(a["refined"][k],a["set"][k]) for k in a["refined"])
        assert np.array_equal(observations["set_location"],observations["refined_location"])
    assert max(errors)<=2.e-5 and all(np.isfinite(t).all() for t in observations.values())
    return observations,dict(seed=app.seed,residual=max(errors),full_forecasts=len(a)+1,continuations=1),extra


@torch.no_grad()
def evaluate(item):
    if item["op"]=="tune2":
        return tune(item["version"])
    if item["op"]=="contract":
        from contract24 import contract
        return contract(item)
    assert item["op"]=="score2"
    mode=item["mode"]
    stage=item["stage"]
    start=item["start"]
    n=item["n"]
    if stage=="repeat":
        prior=ROOT/"private/revision.json"
        assert sha(prior)==item["lock"]
        meta=read(prior)
        assert meta["source"]==sha(SRC/"manifest.json") and meta["plan"]==PLAN
        assert start%32==0 and n==32 and 0<=start<start+n<=PLAN[mode]
        cal=meta["policy"]
        seeds=SEEDS
        dest=ROOT/"products"/stage
    else:
        assert stage in ("inspect","demo")
        meta=None
        cal=policy(item["tune"])
        cal["set"]=read(ROOT/"private/primary.json")["policy"]["set"]
        seeds=(101,)
        dest=ROOT/"products"/item["folder"]
    dest.mkdir(parents=True,exist_ok=True)
    t=clock()
    active=[capture_models(s,meta) for s in seeds]
    before=clock()
    inputs=assay(active[0][0],stage,mode,start,n)
    onset=clock()
    data=[]
    receipts=[]
    for app,models in active:
        q,v,extra=score(app,models,cal,inputs,mode,stage=="demo")
        data.append(q)
        receipts.append(v)
        if stage=="demo":
            from demo_r24 import export
            export(app,inputs,extra,dest,mode,q)
    values={k:np.stack([r[k] for r in data]) for k in data[0]}
    now=clock()
    f=dest/f"{mode}_{start:04d}.npz"
    save(f,**values)
    info=dict(name=f.name,panel=mode,stage=stage,start=start,n=n,seeds=list(seeds),sha=sha(f),info=receipts,
              setup=before-t,reference=onset-before,rollout=now-onset,save=clock()-now,columns=sorted(values),lock=item.get("lock"))
    if stage!="repeat":
        info["summary"]={k:round(float(a.mean()),7) for k,a in values.items() if k.endswith(("_location","_brier","_mix","_delta"))}
    return info
