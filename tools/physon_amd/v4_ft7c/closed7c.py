"""Matched material evidence and end-to-end deployment in FT7C."""
import torch
import numpy as np
import core32 as C
from gate32 import S,R,digest,read
from inputs7 import SEEDS,data
from observer7 import prior_view
from pilot7 import elapsed,packets
from engine7 import predict
from world4 import strict
from physics4 import prepare_mesh
from metrics7 import score as outcomes,packet_score
from history7 import BRANCHES,Enhanced
from separate7 import networks,ORDER
from cases7c import TAGS,check
from learn7c import fixed,tape,training_data,getmodel

READINGS=("E","k","c","brier","coverage_k","coverage_c","sd_k","sd_c","base_k","base_c","alive","unknown")


def build(seed):
    net,prior,policy=networks("FT2",seed)
    models=getmodel(seed)
    options={k:Enhanced(prior,models.heads[k],k).eval().requires_grad_(False) for k in BRANCHES}
    options.update(K=None,I=prior,M=prior)
    return net,prior,policy,models,options


def run(m,net,options,view,series,k,policy,stop=64):
    route="M" if k in BRANCHES else k
    return predict(m,net,options[k],view,series,route,policy,stop=stop,capture=k=="K" and stop==64)


@torch.no_grad()
def validate(seed):
    strict()
    m=prepare_mesh(C.Mesh())
    net,prior,cfg,heads,options=build(seed)
    d=training_data("dev",0)
    view=prior_view(d)
    series=packets(m,d,True)
    for k in options:
        y=run(m,net,options,view,series[:1],k,cfg,stop=37)
        del y
    records={}
    for k in options:
        y,t=elapsed(lambda:run(m,net,options,view,series,k,cfg))
        records[k]=t
        if k=="K":
            inputs=tape(m,prior,d,y)
        del y
    ref=fixed(heads,inputs)
    head={}
    for branch,layer in heads.heads.items():
        z=inputs["raw"][:,0]
        seen=inputs["touch"][:,0]
        token,post,_=layer(branch,z,seen)
        _,hist,_=layer(branch,z,seen,token)
        delta=float((hist-post).abs().max())
        assert (delta>0)==(branch in ("T","H"))
        # Arbitrary unobserved values cannot change the output at visible bonds or the stored state.
        fake=z.masked_fill(~seen[...,None],3.)
        new,p,_=layer(branch,fake,seen)
        assert torch.equal(token,new) and torch.equal(post[seen],p[seen])
        alt={key:v.clone() for key,v in inputs.items()}
        alt["raw"][:,1:]=0.
        alt["target"].zero_()
        early,_,_=layer(branch,alt["raw"][:,0],seen)
        assert torch.equal(early,token)
        head[branch]=dict(change=delta,hidden=True,finite=bool(torch.isfinite(ref[branch]).all()))
    print("VALIDATED",head,flush=True)
    return dict(source="dev",phase="interface",status="PASS",work_units=len(options)*64,heads=head,timings=records)


def assignment(job):
    return SEEDS[job%8],tuple(range(3)) if job<8 else (3,4)


@torch.no_grad()
def score(job):
    strict()
    t0=C.now()
    lock=check()
    seed,blocks=assignment(job)
    assert digest(S/f"models/Heads_{seed}.pt")==lock["weights"][f"Heads_{seed}.pt"]
    net,prior,cfg,heads,options=build(seed)
    m=prepare_mesh(C.Mesh())
    setup=C.now()
    metrics=[]
    timings=[]
    warm=0.
    for b in blocks:
        group,offset=ORDER[b]
        start=C.now()
        d=data(group,offset)
        view=prior_view(d)
        loaded=C.now()
        sources={k:packets(m,d,k=="XB") for k in ("X","XB")}
        sensor=C.now()
        if b==blocks[0]:
            for k in options:
                z=run(m,net,options,view,sources["XB"][:1],k,cfg,stop=37)
                del z
            warm=C.now()-sensor
        shift=(seed-101+3*b)%len(TAGS)
        order=TAGS[shift:]+TAGS[:shift]
        if (seed+b)%2:
            order=order[::-1]
        perf={}
        row=dict(mode=d["mode"].cpu().numpy())
        for tag in order:
            channel,k=tag.split("_")
            series=sources[channel]
            y,t=elapsed(lambda:run(m,net,options,view,series,k,cfg))
            t1=C.now()
            row[tag]=outcomes(y,d).cpu().numpy()
            row[tag+"_pkt"]=packet_score(m,y,d,series).cpu().numpy()
            if k=="K":
                # Every head receives the same full-precision features and live mask.
                inputs=tape(m,prior,d,y)
                fixed_stats=fixed(heads,inputs)
                for branch,v in fixed_stats.items():
                    row[channel+"_"+branch+"_fixed"]=v.cpu().numpy()
                del inputs,fixed_stats
            t["score_s"]=C.now()-t1
            perf[tag]=t
            del y
        metrics.append(row)
        timings.append(dict(group=group,order=order,paths=perf,offset=offset,batch=b,load_s=loaded-start,
                            sensor_s=sensor-loaded,total=C.now()-start))
        print("FT7C",job,b,C.now()-start,flush=True)
    file=S/f"stats/transfer_{job}.npz"
    with file.open("xb") as f:
        np.savez_compressed(f,**{k:np.concatenate([v[k] for v in metrics]) for k in metrics[0]})
    units=len(blocks)*len(TAGS)*64
    return dict(parent="FT2",seed=seed,blocks=blocks,logs=timings,score_hash=digest(file),work_units=units,
                scored_steps=units*128,setup_s=setup-t0,warmup=warm,seconds=C.now()-t0,panel=digest(R/"panel.json"))
