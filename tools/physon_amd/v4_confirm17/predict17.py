"""Joint predictions. True fields, shocks and subsequent images cannot enter the decoder."""
import numpy as np
import torch
from gate32 import W,R,S,digest,read
from preflight17 import models,adaptive
from origin17 import strict,packets,prior_view,C,timed
from metrics17 import stat15,stat16,force17,vdist
from outcome17 import record,call17
from inverse16 import decode,candidate,forecast16
from fork17 import unique,stop,resume
from lockr17 import sealed,fetch,inputs
from design17 import assignment,SOURCES,ARMS


def motion_summary(m,y,truth):
    if "local" not in y:
        y["local"]=y["x"].new_zeros(len(y["x"]),1,m.n,6)
    values,n,series=stat15(m,y,{"truth":truth})
    return values,n,series


def reduce_family(z):
    return z.reshape(len(z)//2,2,*z.shape[1:]).mean(1)


def run3(model,d,frames,opt,order,group):
    p=d["prior"]
    g,rig,base=model["geom"],model["rig"],model["net"]
    probes,shots=frames
    (signal,old),sensing=timed(lambda:unique(model,p,probes,opt),64)
    # One pre-collision state from each trained decoder. All impact routes reuse its output.
    aug,readout=timed(lambda:decode(model["enhanced"],signal,model["train_prior"],opt["enhanced"]),64)
    paired=candidate(aug,model["train_prior"],p,"paired",opt["enhanced"])
    prior=candidate(aug,model["train_prior"],p,"prior",opt["enhanced"])
    if group=="miss":
        assert all(torch.equal(aug[k],prior[k]) for k in aug)
    estimates=dict(field=old,prior=prior,aug=aug,paired=paired)
    checks={a:{k:h.clone() for k,h in z.items()} for a,z in estimates.items()}
    logs={"sensing":sensing,"enhanced":readout}
    table={}
    series={}
    baselines={}
    refs=dict(truth=d["quiet"],material=d["field"],gap=d["gap"])
    jobs=0
    opts=list(estimates)
    if order%2:
        opts.reverse()
    for key in opts:
        if group=="miss" and key in ("paired","prior"):
            continue
        y,cost=timed(lambda:forecast16(g,base,p,estimates[key]),64)
        logs[key]=record(y,cost)
        jobs+=1
        table[key],n16=stat16(y,refs,estimates[key])
        series[key]=reduce_family(vdist(y["x"],d["quiet"]["x"]).double().cpu().numpy())
        if key in ("field","aug"):
            baselines[key]=y
    if group=="miss":
        for key in ("prior","paired"):
            table[key]=table["aug"]
            series[key]=series["aug"]
    for kind in ("quiet","flex"):
        tag=kind+"_"
        truth=d[kind]
        if kind=="flex" and group=="miss":
            assert all(torch.equal(v,d["quiet"][k]) for k,v in truth.items())
            for key in ARMS[15]:
                if key.startswith(tag):
                    q=key.replace(tag,"quiet_",1)
                    table[key],series[key]=table[q],series[q]
            continue
        paths={}
        meta={}
        def store(key,y,active,prob=None,level=None):
            z,n,curve=motion_summary(g.m,y,truth)
            a=active.float()
            b=prob if prob is not None else a
            c=level if level is not None else torch.zeros_like(a)
            ids=torch.stack((a,b,c),1).cpu().numpy()
            paths[key]=(np.column_stack((z,ids)),curve)
            meta["columns"]=list(n)+["active","prob","rms"]
        off=torch.zeros(64,dtype=torch.bool,device=base_device(p))
        store("off",baselines["field"],off)
        store("aug_off",baselines["aug"],off)
        views=shots[kind]
        raw=lambda:forecast16(g,base,p,old,views,rig,model["body"],model["local"],opt["15"])
        ops={"raw":raw,"always":lambda:adaptive(model,p,old,views,opt,"always"),
             "trust":lambda:adaptive(model,p,old,views,opt),"aug_trust":lambda:adaptive(model,p,aug,views,opt)}
        for key in (list(ops)[::-1] if order%2 else ops):
            y,cost=timed(ops[key],64)
            logs[tag+key]=record(y,cost)
            jobs+=1
            if key=="raw":
                store(key,y,~off)
            else:
                store(key,y,y["active"],y["prob"],y["rms"])
                if key=="always":
                    meta["valid"]=y["active"].cpu().numpy()
            del y
        # No cross-case normalization or coupling. Select already integrated physical branches
        # solely by the step-44 decision. Known is a separate oracle diagnostic.
        v,trace=paths["always"]
        neutral,plain=paths["off"]
        for k in ("trust","rms","known"):
            on=meta["valid"] & (v[:,-2]>=.5 if k=="trust" else v[:,-1]>=opt["rms"] if k=="rms" else kind=="flex")
            chosen=np.where(on[:,None],v,neutral)
            seq=np.where(on[:,None],trace,plain)
            if k=="trust":
                # Also run the actual online Transformer. No future reference can pick a branch.
                actual,yseq=paths[k]
                np.testing.assert_array_equal(actual[:,:-2],chosen[:,:-2])
                np.testing.assert_array_equal(yseq,seq)
            else:
                chosen[:,-1]=v[:,-1]
                chosen[:,-2]=on
                paths[k]=(chosen,seq)
        for label,(z,s) in paths.items():
            table[tag+label],series[tag+label]=reduce_family(z),reduce_family(s)
        n15=meta["columns"]
    for k,z in estimates.items():
        assert all(torch.equal(t,checks[k][a]) for a,t in z.items())
    assert set(table)==set(ARMS[15]+ARMS[16]) and jobs==(6 if group=="miss" else 12)
    return dict(values=table,series=series,columns={15:n15,16:n16},logs=logs,jobs=jobs,
                steps=jobs*160,saved=160*(20-jobs),info=dict(nominal=96,physical=192))


def base_device(p):
    return p["x"].device


def run_sheet(model,d,opt,order):
    m=model[0]
    view=prior_view(d)
    values,series,logs,info={},{},{},{}
    for mode in (("X","XB") if order%2 else ("XB","X")):
        frames=packets(m,d,mode=="XB")
        branch,perf=timed(lambda:stop(model,view,frames),64)
        logs[mode+"_prefix"]=perf
        options=("HR","LATCH","coarse","kv")
        for k in options if order%2==0 else options[::-1]:
            key=mode+"_"+k
            fn=lambda:call17(model,view,frames,k,opt) if k=="HR" else resume(model,branch,k,opt)
            y,time=timed(fn,64)
            logs[key]=record(y,time)
            if k!="HR":
                assert not (y["cause"]==3).any()
            if "budget" in y:
                z=y["budget"]
                info[key]=dict(excess=float((z[...,0]-z[...,2]).max()),mean=z.double().mean((0,1)).tolist())
            values[key],names,series[key]=force17(m,y,d)
            del y
        assert branch.frame==48 and not branch.record and not branch.snapshots and not branch.updates
    assert set(values)==set(ARMS[17])
    return dict(values=values,series=series,logs=logs,columns={17:names},jobs=8,steps=768,saved=256,info=info)


@torch.no_grad()
def evaluate(stage,index):
    strict()
    opt=sealed()["policy"]
    seed,batches=assignment(stage,index)
    tick=C.now()
    model=models(stage,seed,True)
    setup=C.now()-tick
    rows=[]
    reports=[]
    layouts=[]
    for j,no in enumerate(batches):
        start=C.now()
        group,i=SOURCES[stage][no]
        d=fetch(stage,no)
        ready=C.now()
        frames,h=inputs(stage,d,model["rig"] if stage==16 else None,group,i)
        assert h==read(R/f"new/new{stage}_{no}.json")["result"]["source"]
        pre=C.now()
        if j==0:
            if stage==17:
                call17(model,prior_view(d),packets(model[0],d,True),"kv",opt)
            else:
                _,est=unique(model,d["prior"],frames[0],opt)
                adaptive(model,d["prior"],est,frames[1]["quiet"],opt)
            warm=C.now()-pre
        result=run3(model,d,frames,opt,seed+no,group) if stage==16 else run_sheet(model,d,opt,seed+no)
        assert all(np.isfinite(z).all() for section in ("values","series") for z in result[section].values())
        layouts.append((d["layout"] if stage==16 else d["mode"]).cpu().numpy())
        rows.append(result)
        reports.append(dict(group=group,batch=no,offset=i,load_s=ready-start,sensor_s=pre-ready,input_hash=h,
                            paths=result["logs"],info=result["info"],seconds=C.now()-start))
        print("COMPLETE",stage,index,no,round(C.now()-start,3),flush=True)
        del frames,d
    data={"columns"+str(k):np.array(v) for k,v in rows[0]["columns"].items()}
    data["layout"]=np.concatenate(layouts)
    for section,prefix in (("values",""),("series","time_")):
        for k in rows[0][section]:
            data[prefix+k]=np.concatenate([z[section][k] for z in rows])
    dest=S/f"stats/repeat{stage}_{index}.npz"
    with dest.open("xb") as f:
        np.savez_compressed(f,**data)
    total=lambda k:64*sum(z[k] for z in rows)
    return dict(stage=stage,index=index,seed=seed,blocks=batches,logs=reports,work_units=total("jobs"),
                scored_steps=total("steps"),saved_steps=total("saved"),setup=setup,warmup=warm,
                seconds=C.now()-tick,name=dest.name,sha=digest(dest),panel=digest(R/"panel.json"))
