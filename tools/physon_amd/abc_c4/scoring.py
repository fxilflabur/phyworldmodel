"""C4: score forecasts conditional on a single observed path. No hidden test information in the posterior."""
import torch
import numpy as np
from trial import RECORD,W,S,read,digest,SEEDS,save_rows,now,inherited,lock,locked
from parent import EXPECTED
from atlas import load_atlas,hashes
from belief import Material,load_model,infer,old,GRID,empirical_cdf,public_inputs,estimate
from perception import predict
from analysis_shared import details
from bank import load
import apparatus as rig

PANELS=dict(test=256,both=256,place=128,notch=128,width=128,novel=128,noise=128)
METHODS=("c3","point","kernel","posterior")
INDEX=8


def weights():
    body=read(RECORD/"release.json")
    assert inherited()==EXPECTED and body["atlas"]==hashes()
    for k in ("belief.py","perception.py","atlas.py","apparatus.py","plate.py","grip.py"):
        assert digest(W/"src"/k)==body["program"]["src/"+k]
    return body["weights"]


def networks(seed,files):
    return dict(c3=old(seed),**{tag:load_model(tag,seed,files) for tag in ("point","posterior")})


def inference(w,tape,z,width):
    g,h=z["geo"],z["read"]
    p,y,_=predict(w["c3"],g,width,h)
    out={"c3":dict(mean=p,y=y)}
    for k in ("posterior","point","kernel"):
        net=w[k if k!="kernel" else "posterior"]
        out[k]=infer(net,tape,g,h,width,k,z["out"].shape[2])
    return out


def gauss(mean,sd):
    threshold=GRID.to(mean.device)
    return .5+.5*torch.erf((threshold-mean[...,None])/(1.41421356*sd[...,None]))


def fit_spread(q,z):
    # Give the non-distributional baselines their own validation residual scale per path and region.
    err=q["mean"]-z["param"]
    return err.square().mean(0).sqrt().clamp_min(.002)


def metrics(z,q,spread):
    p=q["mean"]
    cdf=q["cdf"] if spread is None else gauss(p,spread[None])
    true=empirical_cdf(z["param"],GRID.to(p.device))
    rps=(cdf-true).square().mean((2,4))
    lo=.5+.02*(cdf<.05).float().sum(-1)
    hi=.5+.02*(cdf<.95).float().sum(-1)
    hit=((z["param"]>=lo)&(z["param"]<=hi)).float().mean(2)
    cred=(hi-lo).mean(2)
    param=(p-z["param"]).abs().mean(2)
    common=(q["y"][:,:,:16]-z["out"][:,:,:16]).abs().mean((2,3))
    later=(q["y"][:,:,16:]-z["out"][:,:,16:]).abs().mean((2,3)) if q["y"].shape[2]>16 else None
    items=dict(error=param.mean(-1),k=param[:,:,0],threshold=param[:,:,1],rps=rps.mean(-1),
               k_rps=rps[:,:,0],threshold_rps=rps[:,:,1],k_hit=hit[:,:,0],threshold_hit=hit[:,:,1],
               k_band=cred[:,:,0],threshold_band=cred[:,:,1],early=common[:,:,0],reaction=common[:,:,1],
               breaks=common[:,:,2],motion=common[:,:,3])
    if later is not None:items.update(shifted=later[:,:,1],shifted_break= later[:,:,2])
    if "base" in q:items.update(uncorrected=(q["base"][:,:,:16,: ,1]-z["out"][:,:,:16,:,1]).abs().mean((2,3)))
    return items,torch.stack((lo,hi),-1)


def direct(split,z,w,tape,width):
    # Fresh causal observations. No unused paths or outcomes are passed to the controller.
    n=len(z["geo"])
    m=rig.Rig(width);pr,g=rig.specimens(m,split,0,n)
    path=m.paths[INDEX].expand(n,-1)
    state,h1=rig.measure(m,pr,rig.initial(pr),path[:,0],0)
    state,h2=rig.measure(m,pr,state,path[:,1],1)
    h=torch.stack((h1,h2),1)
    assert torch.equal(h,z["read"][:,INDEX])
    from perception import sensors,instruments
    from grip import public_key
    sensor=sensors(*instruments(g,width),path,h)
    q=estimate(w,tape,g,sensor,public_key(g),actions=z["out"].shape[2])
    p,cost=rig.labels(m,pr,state)
    diff=float((p-z["param"][:,INDEX]).abs().max())
    assert diff<1.e-5 and not cost[:,2].any()
    return q,diff


@torch.no_grad()
def calibrate(seed):
    t=now();files=weights()
    tape=load_atlas(hashes())
    models=networks(seed,files)
    z=load("dev",256)
    pred=inference(models,tape,z,8)
    sd={k:fit_spread(pred[k],z) for k in ("c3","point")}
    z=load("cal",256)
    result=inference(models,tape,z,8)
    actual,phy=direct("cal",z,models["posterior"],tape,8)
    delta={k:float((v-result["posterior"][k][:,INDEX]).abs().max()) for k,v in actual.items()}
    assert max(delta.values())<1.e-5,delta
    summary={}
    for k in METHODS:
        data,_=metrics(z,result[k],sd.get(k))
        summary[k]={key:float(value[:,INDEX].mean()) for key,value in data.items()}
    test=load("sweep",128)
    unseen=infer(models["posterior"],tape,test["geo"],test["read"],8)
    extended,_=metrics(test,unseen,None)
    return dict(controls=summary,sd={k:v.tolist() for k,v in sd.items()},
                audit=delta,phy=phy,actions=float(extended["shifted"][:,INDEX].mean()),wall_s=now()-t,work_units=640*37)


def settings():
    rows=list(details(RECORD,"c-cal"))
    assert len(rows)==8
    cal={key:{k:float(np.mean([r["controls"][k][key] for r in rows])) for k in METHODS}
         for key in ("rps","reaction","error","threshold_hit")}
    best={key:min(METHODS[:-1],key=cal[key].get) for key in ("rps","reaction")}
    return dict(cal=cal,controls=best,panels=PANELS,policy=INDEX,bootstrap=50000,rng=77142817,
                atlas=hashes(),methods=METHODS)


@torch.no_grad()
def confirm(seed):
    t=now()
    cfg=locked()
    files=read(RECORD/"lock.json")["weights"]
    results=[];audit={};examples={}
    tape=load_atlas(cfg["atlas"])
    models=networks(seed,files)
    ss=read(RECORD/f"c-cal/cal_{seed}.json")["result"]["sd"]
    spread={k:torch.tensor(v,device="cuda") for k,v in ss.items()}
    for split,n in PANELS.items():
        width=12 if rig.wide(split) else 8
        z=load(split,n)
        pred=inference(models,tape,z,width)
        live,diff=direct(split,z,models["posterior"],tape,width)
        delta=max(float((v-pred["posterior"][k][:,INDEX]).abs().max()) for k,v in live.items())
        assert max(delta,diff)<1.e-5,(split,delta,diff)
        audit[split]=dict(count=n,estimate=delta,physics=diff)
        for method in METHODS:
            q=pred[method]
            scores,interval=metrics(z,q,spread.get(method))
            if seed==101 and split in ("test","both") and method=="posterior":
                examples[split]=dict(geo=z["geo"][0].tolist(),reading=z["read"][0,INDEX].tolist(),
                    actual=z["param"][0,INDEX].tolist(),mean=q["mean"][0,INDEX].tolist(),
                    cdf=q["cdf"][0,INDEX].tolist(),interval=interval[0,INDEX].tolist(),
                    prior=q["cdf"][0,0].tolist(),first=q["cdf"][0,1].tolist())
            m={}
            for name,x in scores.items():
                m[name]=x[:,INDEX]
                m[name+"_all"]=x[:,7:].mean(1)
                m[name+"_none"]=x[:,0]
                m[name+"_one"]=x[:,1]
            # C3 does not predict the extra commands. No pseudo-label or proxy assigned to it.
            for tag in ("shifted","shifted_break","uncorrected"):
                for suffix in ("","_all","_none","_one"):
                    if tag+suffix not in m:m[tag+suffix]=torch.full_like(m["error"],-1.)
            values=torch.stack(list(m.values()),1).cpu().tolist()
            for i,item in enumerate(values):
                results.append(dict(arm=method,seed=seed,case=i,split=split,**dict(zip(m,item))))
        del pred
    return dict(**save_rows(f"confirm_{seed}",results),demo=examples,audit=audit,wall_s=now()-t,
                work_units=sum(PANELS.values())*37*len(METHODS))


@torch.no_grad()
def twins(seed):
    cfg=locked()
    w=load_model("posterior",seed,weights())
    tape=load_atlas(cfg["atlas"]);m=rig.Rig(8);n=64
    predictions=[];states=[];signals=[]
    for val in (True,False):
        pr,g=rig.specimens(m,"twins",0,n,twin=val)
        st,h=rig.all_paths(m,pr)
        p,c=rig.labels(m,rig.pick(pr,torch.arange(n,device=m.device).repeat_interleave(37)),st)
        assert not c[:,2].any()
        q=infer(w,tape,g,h,8)
        signals.append(h);states.append(p.view(n,37,4,2));predictions.append(q)
    assert torch.equal(*signals)
    assert all(torch.equal(predictions[0][k],predictions[1][k]) for k in ("cdf","mean","w","y"))
    gap=(states[0]-states[1]).abs()[...,1]
    cdf=predictions[0]["cdf"][:,:,:,1]
    lo=.5+.02*(cdf<.05).float().sum(-1)
    hi=.5+.02*(cdf<.95).float().sum(-1)
    cover=[((s[...,1]>=lo)&(s[...,1]<=hi)) for s in states]
    return dict(identical=True,pairs=n,bound=float(gap.mean()/2),interval=float((hi-lo).mean()),
                covers_both=float((cover[0]&cover[1]).float().mean()),work_units=n*37*2)


def freeze():
    for phase in ("bench","assets","atlas","fit","learn","cal","prepare"):
        assert list(details(RECORD,"c-"+phase))
    cfg=settings()
    cfg.update(cal_hash={str(s):digest(RECORD/f"c-cal/cal_{s}.json") for s in SEEDS})
    print(cfg["controls"],cfg["cal"])
    print("SEAL",lock(weights(),cfg))


if __name__=="__main__":freeze()
