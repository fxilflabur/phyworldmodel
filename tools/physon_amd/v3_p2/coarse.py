"""Fixed 10x10 graph stencil and batched autonomous residual integrator."""
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import (W,S,EVAL,CENTER,H,DT,ALPHA,BETA,pack,save_json,read_json,now,cpu_state,digest)
from training import Step,benchmark

BATCH=608
EPOCHS=48
LR=.002
COUNT=608*43


class GridDynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(50,96),nn.LayerNorm(96),nn.SiLU())
        self.msg=nn.Sequential(nn.Conv2d(96,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,96,3,padding=1))
        self.norm=nn.LayerNorm(96)
        self.local=nn.Linear(96,32)
        self.force=nn.Sequential(nn.Linear(48,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,2))
        self.risk=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.constant_(self.risk[-1].bias,-4.5)

    def encode(self, inputs):
        x=self.enc(inputs)
        m=self.msg(x.view(-1,10,10,96).permute(0,3,1,2)).permute(0,2,3,1).reshape(-1,100,96)
        return self.norm(x+m)

    def forward(self, inputs, state, ext, steps, project):
        h=self.encode(inputs)
        context=self.local(h)
        r,v,f=state.chunk(3,dim=-1)
        v0=v
        pieces=[]
        # f is the most recent internal correction, inferred from past motions only.
        for k in range(steps):
            u=ext[:,k,None,:8].expand(-1,100,-1)
            dyn=torch.cat((r*55.,v*1500.,f*1300.,(v-v0)*1200.,u),-1)
            change=self.force(torch.cat((context,dyn.to(context.dtype)),dim=-1))
            f=f+.0001*change.float()
            if project:
                f=f-f.mean(dim=1,keepdim=True)
            v=ALPHA*v+BETA*r+f
            r=r+v
            pieces.append(torch.cat((r,v),-1))
        return torch.stack(pieces,dim=1),h,self.risk(h).float().squeeze(-1)


def model():
    return GridDynamics().to(device="cuda",memory_format=torch.channels_last)


def load_data(device="cuda"):
    p=pack(S/"data/coarse.pt")
    data={k:p[k].to(device) for k in ("res","feat","obs","external","axis")}
    data["starts"]=torch.arange(6,49,device=device)
    data["offsets"]=torch.arange(1,17,device=device)
    return data


def origins(a,b,device="cuda"):
    ids=torch.arange(a,b,device=device).repeat_interleave(8)
    ts=torch.as_tensor(EVAL,device=device).repeat(b-a)
    return ids,ts


def inputs_at(data,i,t):
    r=data["res"][i,t]
    prev=data["res"][i,t-1]
    v=r-prev
    prev_v=prev-data["res"][i,t-2]
    f=v-ALPHA*prev_v-BETA*prev
    ext=data["external"][i[:,None],t[:,None]+data["offsets"]]
    u=data["external"][i,t,None,:].expand(-1,100,-1)
    x=torch.cat((data["feat"][i,t],r*55.,v*1500.,f*1300.,data["axis"][i]/20.,u),-1)
    return x,torch.cat((r,v,f),-1),ext


def truth_at(data,i,t,steps):
    k=t[:,None]+data["offsets"][:steps]
    z=data["res"][i[:,None],k]
    vel=z-data["res"][i[:,None],k-1]
    return torch.cat((z,vel),-1)


def objective_for(data,arm):
    steps=1 if arm=="A1" else 16
    k=data["offsets"][:steps].float().view(1,-1,1,1)
    factors=torch.cat([(25000/k**1.65).expand(-1,-1,-1,2),
                       (16000/k**.84).expand(-1,-1,-1,2)],-1)
    def objective(net,idx):
        i,t=idx//43,idx%43+6
        inputs=inputs_at(data,i,t)
        pred,h,risk=net(*inputs,steps,arm=="AP")
        ref=truth_at(data,i,t,steps)
        err=(pred-ref)*factors
        # Only supervision may read future breakage. Same auxiliary target for all arms.
        y=((data["feat"][i,t+4,:,10]-data["feat"][i,t,:,10])/8).clamp(0.,1.)
        return (torch.sqrt(1+err.square())-1).mean()+.3*F.binary_cross_entropy_with_logits(risk,y)
    return objective


def bench(data,seed,arm):
    g=torch.Generator(device="cuda").manual_seed(seed)
    perm=torch.randperm(COUNT,generator=g,device="cuda")
    batches=[(v,) for v in perm.split(BATCH)]
    return benchmark(model,objective_for(data,arm),batches,LR)


@torch.no_grad()
def forecast(net,data,a,b,project,keep=False,baselines=False):
    net.eval()
    i,t=origins(a,b)
    pred_list=[]
    hist=[]
    base=[]
    for ix,tx in zip(i.split(BATCH),t.split(BATCH)):
        inp,state,ext=inputs_at(data,ix,tx)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            z,h,risk=net(inp,state,ext,16,project)
        pred_list.append(z)
        if keep:
            hist.append(h.float())
        if baselines:
            r,v,_=state.chunk(3,-1)
            pieces=[]
            for _ in range(16):
                v=ALPHA*v+BETA*r
                r=r+v
                pieces.append(torch.cat((r,v),-1))
            base.append(torch.stack(pieces,1))
    pred=torch.cat(pred_list)
    ref=None if keep else truth_at(data,i,t,16)
    horizons=[h-1 for h in H]
    def metrics(diff):
        delta=diff[:,horizons]
        per_step=torch.linalg.vector_norm(delta[...,:2],dim=-1).mean(-1)
        vel_error=delta[...,2:].mean(-2)/DT
        p_error=torch.linalg.vector_norm(vel_error,dim=-1)
        return torch.stack((per_step,p_error),-1).reshape(b-a,8,4,2).cpu().numpy()
    res={} if keep else {"main":metrics(pred-ref)}
    if baselines:
        res["servo"]=metrics(torch.cat(base)-ref)
        o=data["obs"]
        v=o[i,t]-o[i,t-1]
        off=data["offsets"]
        xp=o[i,t][:,None]+off[None,:,None,None]*v[:,None]
        true=o[i[:,None],t[:,None]+off]
        vel=true-o[i[:,None],t[:,None]+off-1]
        res["cv"]=metrics(torch.cat((xp-true,v[:,None]-vel),dim=-1))
    if keep:
        # Cache initial hidden states and predicted, not observed, local block displacements.
        dz=pred[:,horizons,:,:2]-data["res"][i,t][:,None]
        res["context"]=torch.cat(hist).reshape(b-a,8,100,96).cpu()
        res["disp"]=dz.permute(0,2,1,3).reshape(b-a,8,100,4,2).cpu()
    return res


def train(arm,seed,use_graph):
    started=now()
    data=load_data()
    net=model()
    g=torch.Generator(device="cuda").manual_seed(seed*100+73)
    first=torch.arange(BATCH,device="cuda")
    step=Step(net,objective_for(data,arm),(first,),LR,graph=use_graph)
    start=now()
    wall_train=0.
    val_s=0.
    best=float("inf")
    records=[]
    trace=[]
    for ep in range(EPOCHS):
        net.train()
        start_ep=now()
        order=torch.randperm(COUNT,generator=g,device="cuda")
        losses=torch.empty(43,device="cuda")
        for j,idx in enumerate(order.split(BATCH)):
            losses[j]=step((idx,),(ep+j/43)/EPOCHS)
        wall_train+=now()-start_ep
        trace.append(float(losses.mean()))
        if not np.isfinite(trace[-1]):
            raise RuntimeError(f"Nonfinite {arm} epoch {ep}")
        if (ep+1)%4==0:
            tv=now()
            dev=forecast(net,data,716,793,arm=="AP")["main"]
            assert np.isfinite(dev).all()
            score=float(dev[:,:,2:,0].mean())
            records.append([ep+1,score])
            if score<best:
                best=score
                best_state=cpu_state(net)
                best_ep=ep+1
            val_s+=now()-tv
            print(arm,seed,ep+1,"loss",trace[-1],"dev",score,flush=True)
    net.load_state_dict(best_state)
    dest=S/"models"/f"{arm}_{seed}.pt"
    torch.save(best_state,dest)
    # No test scores here. AP passes only current coarse representations to downstream stages.
    if arm=="AP":
        cache=forecast(net,data,0,1024,True,keep=True)
        torch.save({k:cache[k] for k in ("context","disp")},S/"work"/f"context_{seed}.pt")
    return dict(arm=arm,seed=seed,params=sum(p.numel() for p in net.parameters()),batch=BATCH,epochs=EPOCHS,
                train_examples=COUNT*EPOCHS,setup_s=start-started,train_s=wall_train,validation_s=val_s,
                effective_per_s=COUNT*EPOCHS/wall_train,best_epoch=best_ep,dev_history=records,
                losses=trace,graph=use_graph,weights_sha=digest(dest),wall_s=now()-started)


def evaluate(seed):
    data=load_data()
    scores={}
    net=model()
    for arm in ("A1","AM","AP"):
        net.load_state_dict(pack(S/"models"/f"{arm}_{seed}.pt"))
        y=forecast(net,data,870,1024,arm=="AP",baselines=arm=="A1")
        scores[arm]=y.pop("main")
        scores.update(y)
        if arm=="AM":
            scores["AM_P"]=forecast(net,data,870,1024,True)["main"]
    assert all(np.isfinite(v).all() for v in scores.values())
    np.savez_compressed(S/"stats"/f"dynamics_{seed}.npz",**scores)
    return {k:v.mean((0,1)).tolist() for k,v in scores.items()}
