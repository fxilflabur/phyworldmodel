"""Sparse on-demand replay from causal states. No fine logits, true labels or Oracle fields as inputs."""
import time
import math
import numpy as np
import torch
from torch.nn import functional as F

from common import W,S,CENTER,EVAL,pack,read_json,now,k_counts,digest
import coarse
import policy
import fine

BATCH=32
TEST_RATES=(0.,.1,.2,1/3,.5,.75,1.)


def patch(data,rows,blocks,params):
    # Rows index independent histories, blocks index only the regions scheduled for refinement.
    nidx=data["nodes_in_patch"][blocks]
    eidx=data["blocks"][blocks]
    n=data["nodes"][rows[:,None],nidx]
    e=data["edges"][rows[:,None],eidx]
    src,dst,r=data["ls"],data["ld"],data["lr"]
    direction=n[:,dst,:2]-n[:,src,:2]
    length=direction.norm(dim=-1).clamp_min(1.e-6)
    u=direction/length[...,None]
    u0,u1=u.unbind(-1)
    dv=n[:,dst,2:4]-n[:,src,2:4]
    shear=(dv[...,0]*u1-dv[...,1]*u0).abs()/5.
    opening=(dv*u).sum(-1)/5.
    ext=data["external"][rows]
    a,b,c,d,phase,hold,rate,delta=[f[:,None] for f in ext.unbind(-1)]
    uau=u0*(a*u0+b*u1)+u1*(c*u0+d*u1)
    stretch=e[...,7]
    logit=(stretch*5).half().float()*(params["slope"]/5.)+params["bias"]
    ex=torch.stack((e[...,0],length/r,stretch*5,e[...,1],(r/2.6).expand_as(stretch),logit.clamp(-30,30),
                    5*(e[...,1]-e[...,3]),10*(e[...,1]-e[...,2]),5*(stretch-e[...,5]),
                    10*(stretch-e[...,4]),e[...,6]*5,opening,shear,10*rate*phase*uau,
                    10*rate*delta*uau,phase.expand_as(stretch),u0*u0-u1*u1,2*u0*u1,
                    hold.expand_as(stretch),(10*rate).expand_as(stretch)),dim=-1)
    nx=torch.cat((n[:,:,:2]-n[:,:,:2].mean(1,keepdim=True),n[:,:,2:4]/5.,n[:,:,4:]),dim=-1)
    return nx.half().float(),ex.half().float()


def selection_plan(rate,n):
    # Number of calls is fixed by the budget, not the score. Build shape-only indices on CPU.
    k=k_counts(n,rate)
    groups=[]
    for start in range(0,n,BATCH):
        part=k[start:start+BATCH]
        row=np.repeat(np.arange(len(part)),part)
        col=np.arange(len(row))-np.repeat(part.cumsum()-part,part)
        groups.append((start,start+len(part),*[torch.as_tensor(v,device="cuda") for v in (part,row,col)]))
    return groups


@torch.no_grad()
def run(seed,quick=False):
    start=now()
    p,par=fine.setup_data()
    data={k:v.cuda() for k,v in pack(S/"data/timing.pt").items()}
    coarse_d=coarse.load_data()
    i,t=coarse.origins(870,1024)
    net=coarse.model()
    net.load_state_dict(pack(S/"models"/f"AP_{seed}.pt"))
    net.eval()
    fc,cal=fine.fitted("FC",seed,p)
    router=policy.fitted(seed)
    center=torch.where(data["cm"])[0]
    blocks=torch.as_tensor(CENTER,device="cuda")
    rows_all=torch.arange(len(i),device="cuda")
    ref_h=fine.load_context(seed)[870:,:,list(CENTER)].reshape(-1,36,96)
    n=len(i)
    allowed=cal["fine"]
    base=cal["base"]
    test_size=128 if quick else n
    setup_s=now()-start
    # Audit the data path before timing it. Use multiple loading modes and time steps.
    picks=np.linspace(0,n*36-1,256).astype(np.int64)
    pick=torch.tensor(picks,device="cuda")
    nx,ex=patch(data,pick//36,pick%36,par)
    rx=p["test_nx"][picks].cuda().float()
    re=p["test_ex"][picks].cuda().float()
    re[:,:,5]=(re[:,:,2]*(par["slope"]/5.)+par["bias"]).clamp(-30.,30.).half().float()
    dx=float((nx[:,:,2:]-rx[:,:,2:]).abs().max())
    de=float((ex-re).abs().max())
    assert dx<.003 and de<.005,(dx,de)
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        f1=fc(nx,ex,ref_h[pick//36,pick%36])[0]
        f2=fc(rx,re,ref_h[pick//36,pick%36])[0]
    delta=(fine.survival_prob_and_logit(f1)[0]-fine.survival_prob_and_logit(f2)[0]).abs()
    parity=dict(n=256,node_max=dx,edge_max=de,prob_mae=float(delta.mean()),prob_max=float(delta.max()))
    assert parity["prob_mae"]<.001
    def step(g,rate):
        s,e,k,r,c=g
        rows=rows_all[s:e]
        # Score from fresh coarse hidden states only. Include cheap branch everywhere.
        t0,t1,t2,t3,t4=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
        t0.record()
        raw=data["edges"][s:e][:,data["central_edges"],7]
        low=((raw*5).half().float()*(par["slope"]/5.)+par["bias"]).clamp(-30.,30.).half().float()
        mixed=low*base["scale"]+base["bias"]
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            h=net.encode(coarse.inputs_at(coarse_d,i[s:e],t[s:e])[0]).float()[:,blocks]
        t1.record()
        if 0<rate<1:
            logits=router(h,k/36.)[0]
            order=torch.argsort(logits,dim=1,descending=True,stable=True)
            chosen=order[r,c]
        else:
            chosen=c
        t2.record()
        if len(r)>0:
            nx,ex=patch(data,rows[r],chosen,par)
            context=h[r,chosen]
        t3.record()
        if len(r)>0:
            scores=[]
            for low_j in range(0,len(r),256):
                sl=slice(low_j,low_j+256)
                with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                    hazard=fc(nx[sl],ex[sl],context[sl])[0]
                scores.append(fine.survival_prob_and_logit(hazard[:,center])[1])
            mixed[r,chosen]=torch.cat(scores)*allowed["scale"]+allowed["bias"]
        t4.record()
        return (t0,t1,t2,t3,t4),mixed,chosen
    timings={}
    ordered=np.roll(np.arange(len(TEST_RATES)),seed-42).tolist()
    for j in ordered:
        rate=TEST_RATES[j]
        plan=selection_plan(rate,test_size)
        for group in plan[:3]:
            step(group,rate)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_rate=now()
        recs=[step(group,rate) for group in plan]
        wall=now()-start_rate
        stages=np.array([[ev[k].elapsed_time(ev[k+1]) for k in range(4)] for ev,_,_ in recs])
        predicted=torch.cat([v for _,v,_ in recs])
        assert torch.isfinite(predicted).all()
        calls=sum(len(group[3]) for group in plan)
        assert calls==int(round(test_size*36*rate))
        chosen=torch.zeros(test_size,36,dtype=torch.bool,device="cuda")
        for g,(_,_,choice) in zip(plan,recs):
            chosen[g[0]+g[3],choice]=True
        k=torch.as_tensor(k_counts(test_size,rate),device="cuda")
        cached=policy.select(router(ref_h[:test_size],k/36.)[0],k)
        valid=data["edges"][:test_size][:,data["central_edges"],0]>.5
        # Labels used for scoring only, after the timed inference.
        truth=p["test_ystep"][:test_size*36].cuda()[:,center].view(test_size,36,-1)>0
        cost=F.binary_cross_entropy_with_logits(predicted,truth.float(),reduction="none")
        bpred=predicted>=torch.where(chosen[...,None],allowed["threshold"],base["threshold"])
        f1=2.*((bpred & truth)&valid).sum()/(((bpred&valid).sum()+(truth&valid).sum()).clamp_min(1))
        timings[str(j)]=dict(rate=rate,n=test_size,batch=BATCH,groups=len(plan),calls=calls,wall_s=wall,
                stage_ms=stages.sum(0).tolist(),p50_ms=float(np.median(stages.sum(1))),
                p95_ms=float(np.quantile(stages.sum(1),.95)),examples_per_s=test_size/wall,
                peak_MiB=torch.cuda.max_memory_allocated()/2**20,subset_disagreements=int((chosen!=cached).sum()),
                nll=float(cost[valid].double().mean()),f1=float(f1))
    return dict(seed=seed,setup_s=setup_s,parity=parity,times=timings,order=ordered,wall_s=now()-start)
