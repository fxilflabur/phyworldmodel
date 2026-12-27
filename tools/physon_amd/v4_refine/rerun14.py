"""One disjoint retest; controls consume identical sensors and integration schedules."""
import numpy as np
import torch
from gate32 import W,R,S,digest,read
from base14 import C,prior2,build,prior_view,advance,POLICY,solid,packets,elapsed,timed,strict
from measure14 import score11,score12,score13,score14,cost,rollout,rollout12,simulate,networks,Gain
from calibrate14 import original,network,make3,exposures
from adjust14 import Engagement,forecast11,forecast12,pool,interrupted
from replicate14 import sealed
from confirm14 import fetch,camera,image_hash
from plan14 import SOURCES,assignment,EXP
from rules14 import ARMS
from rig13 import Rig
from volume13 import Mesh3,expand
from observer13 import predict
from belief14 import bank,pick
from raster9 import captured
from cache14 import jpeg


def system(stage,seed,settings):
    if stage<=12:
        m,base,entries=build(seed)
        nets=network(11,seed) if stage==11 else (networks(seed)["V"],network(12,seed,"V"))
        return m,base,entries["HR"],nets
    rig=Rig(Mesh3("cuda"))
    sensor=Gain(network(13,seed),settings["velocity"])
    return rig,solid(seed),sensor,network(14,seed) if stage==14 else None


def positions(y,truth,stage):
    ref=truth["x"][:,32:] if stage<=12 else truth["x"]
    return (y["x"]-ref).norm(dim=-1).mean(-1).cpu().numpy()


def run_one(stage,seed,no,model,d,image,setting,new,preheat=False):
    labels=ARMS[stage] if stage!=14 else ("joint","engaged")
    j=(seed-101+no)%len(labels)
    order=labels[j:]+labels[:j]
    if (no+seed)%2:
        order=order[::-1]
    if stage<=12:
        m,net,entry,heads=model
        view=prior_view(d)
        layout=d["mode"]
        if stage==11:
            series={k:packets(m,d,k=="XB") for k in ("X","XB")}
        else:
            clear,lossy,mask=image
    else:
        rig,net,sensor,posterior=model
        observer=Engagement(sensor,new["13"])
        layout=d["layout"]
        if stage==13:
            partial=interrupted(image)
        if stage==14:
            p=d["public"]
            public=expand(dict(p,v=p["v"]+d["bias"]),4)
            reference=torch.arange(4,device=rig.device).repeat(16)
    times={}
    values={}
    curves={}
    for key in order:
        if stage==11:
            mode,path=key.split("_")
            args=(m,net,entry,view,series[mode])
            if path=="force":
                fn=lambda:forecast11(*args,heads,new["11"])
            elif path=="LATCH":
                fn=lambda:advance(*args,POLICY,True)
            else:
                fn=lambda:rollout(*args,"HR",(.29,.32))
        if stage==12:
            if key in ("clear","jpeg"):
                fn=lambda:simulate(m,net,entry,view,clear if key=="clear" else lossy,heads[0],"V")
            elif key=="gate":
                fn=lambda:rollout12(m,net,entry,view,lossy,heads[1],"V","gate",setting["V"])
            else:
                fn=lambda:forecast12(m,net,entry,view,lossy,heads[1],new["12"])
        if stage==13:
            frames=partial if key.startswith("drop") else image
            alg=observer if key.endswith("contact") else sensor
            fn=lambda:predict(rig,net,alg,d["public"],frames,"fixed" if key=="fixed" else "multi",
                              alpha=setting["fixed"][0],beta=setting["fixed"][1])
        if stage==14:
            alg=sensor if key=="joint" else observer
            fn=lambda:bank(rig,net,public,image,posterior,setting["learned"],alg)
        if preheat:
            fn()
            return
        if stage!=14:
            y,meta=elapsed(fn)
        else:
            (y,q),meta=timed(fn,64)
        end=C.now()
        assert y["finite"] and not y["violations"].any()
        if stage==11:
            values[key],columns=score11(y,d)
            if key=="force":
                assert not (y["cause"]==3).any() and y["work"][:,-2:].abs().max()<2.e-6
        elif stage==12:
            values[key],columns=score12(y,d,mask,"V")
        elif stage==13:
            values[key],columns=score13(y,d["truth"])
        else:
            probs={"contact_blend":pool(q,new["14"])} if key=="engaged" else {
                 "joint":q["learned"].softmax(-1),"analytic":(q["explicit"]/setting["explicit"]).softmax(-1),
                 "blend":pool(q,new["14"])}
            for name,pred in probs.items():
                assert (pred[:,0]-.25).abs().max()<.001
                p=pred[:,-1]
                z=pick(y,p.argmax(-1),False)
                v,columns=score14(z,d["truth"],p,reference)
                values[name]=v.reshape(16,4,-1).mean(1)
                curves[name]=positions(z,d["truth"],14).reshape(16,4,41).astype(float).mean(1)
                del z
        if stage!=14:
            curves[key]=positions(y,d if stage<=12 else d["truth"],stage)
        meta.update(post_s=C.now()-end,worlds=len(y["x"]),finite=True,violations=0,residual=float(y["residual"].max()))
        times[key]=meta
        del y
    assert set(values)==set(ARMS[stage])
    for name,v in values.items():
        assert np.isfinite(v).all()
        np.testing.assert_allclose(curves[name][:,-1],v[:,0],atol=1.e-9)
    return dict(values=values,names=columns,curves=curves,times=times,layout=layout.cpu().numpy())


@torch.no_grad()
def practice(stage,seed):
    strict()
    assert not (R/"lock.json").exists()
    old=original()["settings"]
    new=read(R/"options.json")["chosen"]
    model=system(stage,seed,old)
    image=None
    if stage<=12:
        d=prior2("dev")
        if stage==12:
            frames,mask=captured(d["x"],2026155177)
            image=frames,jpeg(frames,65)[0],mask
    else:
        d=make3(model[0].mesh,stage,"dev",0,True)
        image=exposures(model[0],d,stage,"cal",0,True)
    args=(stage,seed,0,model,d,image,old,new)
    run_one(*args,preheat=True)
    y=run_one(*args)
    info={k:cost(v,y["names"]) for k,v in y["values"].items()}
    return dict(status="PASS",source="dev",stats=info,times=y["times"],work_units=sum(v["worlds"] for v in y["times"].values()))


@torch.no_grad()
def run(stage,index):
    strict()
    new=sealed()["settings"]
    old=original()["settings"]
    seed,blocks=assignment(stage,index)
    start=C.now()
    model=system(stage,seed,old)
    setup=C.now()-start
    rows=[]
    logs=[]
    total=0
    for seq,j in enumerate(blocks):
        t0=C.now()
        parent=11 if stage==12 else stage
        group,i=SOURCES[parent][j]
        d=fetch(parent,j)
        ready=C.now()
        image=None
        sha="none"
        if stage>=13:
            image=exposures(model[0],d,stage,group,i)
            sha=image_hash(image)
            assert sha==read(R/f"new/sourceR{stage}_{j}.json")["result"]["sensor"]
        if stage==12:
            image=camera(j)
            sha=read(R/f"new/sourceR11_{j}.json")["result"]["sensor"]
        a=C.now()
        args=stage,seed,j,model,d,image,old,new
        if not seq:
            run_one(*args,preheat=True)
            warmup=C.now()-a
        y=run_one(*args)
        rows.append(y)
        total+=sum(a["worlds"] for a in y["times"].values())
        logs.append(dict(group=group,offset=i,batch=j,read_s=ready-t0,sensor_s=a-ready,input_hash=sha,
                         paths=y["times"],wall_s=C.now()-t0))
        print("R",stage,index,j,round(C.now()-t0,2),flush=True)
        del image,args,d
    dest=S/f"stats/r{stage}_{index}.npz"
    output={"columns":np.array(rows[0]["names"]),"layout":np.concatenate([r["layout"] for r in rows])}
    for k in ARMS[stage]:
        output[k]=np.concatenate([q["values"][k] for q in rows])
        output["curve_"+k]=np.concatenate([q["curves"][k] for q in rows])
    with dest.open("xb") as stream:
        np.savez_compressed(stream,**output)
    assert total==len(blocks)*64*(8 if stage==14 else len(ARMS[stage]))
    return dict(stage=stage,index=index,seed=seed,blocks=blocks,logs=logs,work_units=total,scored_steps=total*EXP[stage],
                setup=setup,warmup=warmup,seconds=C.now()-start,name=dest.name,sha=digest(dest),panel=digest(R/"panel.json"))
