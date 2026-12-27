"""Deploy frozen FT2+FT7C with independently switched constitutive fusion."""
from dataclasses import replace
import torch
import numpy as np
import core32 as C
from inputs7 import SEEDS,FRAMES
from gate32 import R,W,S,read,digest
from world4 import strict
from physics4 import prepare_mesh
from engine7 import predict
from observer7 import prior_view
from history7 import Heads,Enhanced
from metrics7 import score,packet_score
from pilot7 import elapsed,packets,same
from separate7 import networks
from trial7 import development
from cases7d import K7C,ORDER,connection,check,dataset
from contrast7d import LABELS,METHODS


def build(seed):
    lock=connection()
    m=prepare_mesh(C.Mesh())
    base,prior,rule=networks("FT2",seed)
    f=K7C/f"models/Heads_{seed}.pt"
    assert digest(f)==lock["weights"][f.name]
    heads=Heads()
    heads.load_state_dict(C.pack(f))
    heads=heads.eval().requires_grad_(False).cuda()
    g=Enhanced(prior,heads.heads["G"],"G").eval()
    h=Enhanced(prior,heads.heads["H"],"H").eval()
    reduced=replace(rule,stiffness=0.)
    return m,base,dict(OPEN=(None,"OPEN",rule),K=(None,"K",rule),N=(prior,"N",rule),R=(prior,"RISK",rule),
                        IR=(prior,"I",reduced),GR=(g,"RISK",rule),HR=(h,"RISK",rule),H=(h,"M",rule),LAST=(h,"LAST",reduced))


def route(m,base,entry,view,seq,stop=64):
    observer,mode,cfg=entry
    return predict(m,base,observer,view,seq,mode,cfg,stop=stop)


@torch.no_grad()
def pilot(seed):
    strict()
    m,base,paths=build(seed)
    d=development()
    view=prior_view(d)
    series=packets(m,d,True)
    tests={}
    for k in ("IR","H","GR","HR"):
        warm=route(m,base,paths[k],view,series[:1],37)
        del warm
    for k in ("IR","H","GR","HR"):
        y,t=elapsed(lambda:route(m,base,paths[k],view,series))
        tests[k]=t
        if k=="HR":
            obs,_,cfg=paths[k]
            z=predict(m,base,obs,view,series,"M",replace(cfg,stiffness=0.))
            eq=same(y,z)
            assert eq["equal"]
            assert all(torch.equal(y["logs"][0][i],old[i]) for i in (2,3,4,5,6,7,8,9))
            assert (y["x"][:,-1]-end).abs().max()>0
        if k=="H":
            old=y["logs"][0]
            end=y["x"][:,-1].clone()
        del y
    return dict(status="PASS",dev=True,initial_equal=True,transfer_changes=True,correspondence=eq,perf=tests,work_units=64*5)


def assignment(job):
    assert job in range(32)
    return SEEDS[job%8],((0,1,2),(3,4,5),(6,7,8),(9,10))[job//8]


@torch.no_grad()
def evaluate(job):
    strict()
    t0=C.now()
    lock=check()
    seed,blocks=assignment(job)
    m,base,paths=build(seed)
    rows=[]
    logs=[]
    ready=C.now()
    warm=0.
    for b in blocks:
        g,start=ORDER[b]
        t=C.now()
        d=dataset(g,start)
        view=prior_view(d)
        loaded=C.now()
        src={key:packets(m,d,key=="XB") for key in ("X","XB")}
        for u,v in zip(src["X"],src["XB"]):
            assert torch.equal(u.xy,v.xy) and torch.equal(u.seen,v.seen)
        sensor=C.now()
        if b==blocks[0]:
            for k in ("K","N","IR","R","GR","HR","H"):
                z=route(m,base,paths[k],view,src["XB"][:1],37)
                del z
            warm=C.now()-sensor
        shift=(3*b+seed-101)%len(LABELS)
        order=LABELS[shift:]+LABELS[:shift]
        if (b+seed)%2:
            order=order[::-1]
        row=dict(mode=d["mode"].cpu().numpy())
        timers={}
        for tag in order:
            if tag=="OPEN":
                k=tag
                seq=[]
            else:
                c,k=tag.split("_")
                seq=src[c][-1:] if k=="LAST" else src[c]
            y,tm=elapsed(lambda:route(m,base,paths[k],view,seq))
            tic=C.now()
            row[tag]=score(y,d).cpu().numpy()
            if seq:
                row[tag+"_pkt"]=packet_score(m,y,d,seq).cpu().numpy()
            row[tag+"_curve"]=(y["x"][:,1:]-d["x"][:,33:]).norm(dim=-1).mean(-1).cpu().numpy()
            timers[tag]=dict(**tm,score_s=C.now()-tic)
            del y
        rows.append(row)
        logs.append(dict(batch=b,group=g,order=order,paths=timers,load_s=loaded-t,sensor_s=sensor-loaded,seconds=C.now()-t))
        print("FT7D",job,seed,b,round(C.now()-t,3),flush=True)
    f=S/f"stats/final_{job}.npz"
    with f.open("xb") as fp:
        np.savez_compressed(fp,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    u=len(blocks)*64*len(LABELS)
    return dict(job=job,parent="FT2",seed=seed,blocks=blocks,logs=logs,score_hash=digest(f),work_units=u,
                scored_steps=u*128,setup_s=ready-t0,warmup=warm,seconds=C.now()-t0,panel=digest(R/"panel.json"))
