"""Equal sensor budgets, unchanged weights, independent physical switches."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
import core32 as C
from gate32 import R,S,digest,read
from world4 import strict
from inputs7 import data,SEEDS,PRIORS
from observer7 import prior_view
from engine7 import predict
from pilot7 import elapsed,packets,same
from physics4 import prepare_mesh
from metrics7 import score,packet_score
from separate7 import networks,original,check,F7,K7,mapping,STUDY,TAGS,ORDER


def development():
    meta=read(F7/"records/prepared.json")["files"]
    pieces=[]
    for i in range(0,64,16):
        p=K7/f"work/dev_{i:04d}.pt"
        assert digest(p)==meta[p.name]["sha"]
        pieces.append(C.pack(p))
    return {k:torch.cat([p[k] for p in pieces]).cuda() for k in pieces[0]}


@torch.no_grad()
def pilot(seed):
    strict()
    assert seed==101
    original(True)
    m=prepare_mesh(C.Mesh())
    d=development()
    view=prior_view(d)
    pkt=packets(m,d,True)
    logs={}
    for p in PRIORS:
        net,z,cfg=networks(p,seed)
        for k in STUDY:
            mode,policy=mapping(k,cfg)
            warm=predict(m,net,z,view,pkt[:1],mode,policy,stop=37)
            del warm
        measured={}
        ref=predict(m,net,z,view,pkt,"M",replace(cfg,stiffness=0.))
        same_weight=None
        for key in STUDY:
            mode,rule=mapping(key,cfg)
            y,t=elapsed(lambda:predict(m,net,z,view,pkt,mode,rule))
            if key=="R":
                match=same(y,ref)
                assert match["equal"]
            if key=="C":
                assert not (y["cause"]==3).any()
            if key in ("M","R","C","Q","Z"):
                log=y["logs"][0]
                if same_weight is None:
                    same_weight=log
                # Before motion can diverge, the first observation has the same learned posterior.
                assert all(torch.equal(log[j],same_weight[j]) for j in (2,3,4,5,6,7,8))
            measured[key]=t
            del y
        logs[p]=dict(controls=True,parity=match,metrics=measured)
        print("PROBE",p,match["equal"],flush=True)
    return dict(status="PASS",mode="dev",n=64,experiments=logs,work_units=64*len(PRIORS)*len(STUDY))


def assignment(job):
    assert job in range(32)
    return PRIORS[job%2],SEEDS[job//2%8],tuple(range(3)) if job<16 else (3,4)


@torch.no_grad()
def run(job):
    strict()
    t0=C.now()
    q=check()
    p,seed,batches=assignment(job)
    m=prepare_mesh(C.Mesh())
    net,obs,cfg=networks(p,seed)
    rows=[]
    log=[]
    warm=0.
    ready=C.now()
    for b in batches:
        g,offset=ORDER[b]
        tick=C.now()
        d=data(g,offset)
        view=prior_view(d)
        loaded=C.now()
        src={name:packets(m,d,name=="XB") for name in ("X","XB")}
        for a,c in zip(src["X"],src["XB"]):
            assert torch.equal(a.xy,c.xy) and torch.equal(a.seen,c.seen)
        sensor=C.now()
        if b==batches[0]:
            for k in STUDY:
                mode,policy=mapping(k,cfg)
                y=predict(m,net,obs,view,src["XB"][:1],mode,policy,stop=37)
                del y
            warm=C.now()-sensor
        first=(seed-101+b*3+int(p=="FT6"))%len(TAGS)
        order=TAGS[first:]+TAGS[:first]
        if (seed+b)%2:
            order=order[::-1]
        values=dict(mode=d["mode"].cpu().numpy())
        perf={}
        for key in order:
            channel,k=key.split("_")
            name,rule=mapping(k,cfg)
            seq=src[channel]
            y,t=elapsed(lambda:predict(m,net,obs,view,seq,name,rule))
            a=C.now()
            values[key]=score(y,d).cpu().numpy()
            values[key+"_pkt"]=packet_score(m,y,d,seq).cpu().numpy()
            perf[key]=dict(**t,score_s=C.now()-a)
            del y
        rows.append(values)
        log.append(dict(batch=b,group=g,offset=offset,order=order,paths=perf,load_s=loaded-tick,sensor_s=sensor-loaded,
                        seconds=C.now()-tick))
        print("TRIAL",job,b,round(C.now()-tick,3),flush=True)
        del d,view,src
    file=S/f"stats/trial_{job}.npz"
    with file.open("xb") as f:
        np.savez_compressed(f,**{k:np.concatenate([v[k] for v in rows]) for k in rows[0]})
    n=64*len(batches)*len(TAGS)
    return dict(job=job,parent=p,seed=seed,blocks=batches,logs=log,score_hash=digest(file),setup_s=ready-t0,
                warmup=warm,panel=digest(R/"panel.json"),work_units=n,scored_steps=n*128,seconds=C.now()-t0)
