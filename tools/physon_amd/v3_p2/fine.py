"""P1 dual-stream training with a held-out policy split and optional frozen coarse context."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import (S,W,P1_FILE,SPLITS,CENTER,pack,read_json,save_json,now,cpu_state,digest)
from training import Step,benchmark
from models_p1_fine import P1DualQKV,_coupled_outputs,survival_coupled_loss,survival_prob_and_logit


BS=128
EPOCHS=18
LR=.001


class Fine(P1DualQKV):
    def __init__(self,ls,ld,condition):
        super().__init__(ls,ld,hidden=80,skip_w=128,oracle=False)
        from capture_layer import CaptureLayer
        with torch.random.fork_rng(devices=[]):
            self.l1=CaptureLayer(self.l1)
            self.l2=CaptureLayer(self.l2)
        self.condition=condition
        if condition:
            self.adapter=nn.Sequential(nn.Linear(96,80),nn.SiLU(),nn.Linear(80,80))
            nn.init.zeros_(self.adapter[-1].bias)
            nn.init.zeros_(self.adapter[-1].weight)

    def forward(self,nx,ex,context):
        x=nx[:,:,2:8]
        nu,nv=x[:,self.ls],x[:,self.ld]
        skip=self.skip_enc(torch.cat((ex,.5*(nu+nv),(nu-nv).abs()),-1))
        h=self.node_enc(x)
        if self.condition:
            h=h+.2*self.adapter(context)[:,None,:]
        h=self.l1(h,ex,self.es,self.ed)
        h=self.l2(h,ex,self.es,self.ed)
        hu,hv=h[:,self.ls],h[:,self.ld]
        inp=torch.cat((skip,.5*(hu+hv),(hv-hu).abs(),ex),-1)
        return _coupled_outputs(ex[:,:,5],ex[:,:,3],self.h_head(inp),self.d_head(inp).squeeze(-1))


def setup_data():
    p=pack(P1_FILE)
    params=read_json(S/"data/dataset.json")["params"]
    return p,params


def source(p,split):
    if split=="policy":
        q=pack(S/"data/policy.pt")
        return {k:q[k] for k in ("nx","ex","ystep","meta")}
    a,b=SPLITS[split]
    sp,offset,stride=("train",0,48) if split=="fit" else (("test",870,288) if split=="test" else ("val",716,288))
    sl=slice((a-offset)*stride,(b-offset)*stride)
    keys=("nx","ex","ystep","meta")+(("yd",) if split=="fit" else ())
    d={k:p[sp+"_"+k][sl] for k in keys}
    assert int(d["meta"][0,0])==a and int(d["meta"][-1,0])==b-1
    return d


def materialize(p,par,split,ctx,device="cuda"):
    src=source(p,split)
    md=src.pop("meta").long().to(device)
    d={k:v.to(device,copy=True) for k,v in src.items()}
    ex=d["ex"]
    ex[:,:,5]=(ex[:,:,2].float()*(par["slope"]/5.)+par["bias"]).clamp(-30,30).half()
    d["ctx"]=ctx[md[:,0],md[:,1]//6-1,md[:,2]]
    return d


def load_context(seed,device="cuda"):
    return pack(S/"work"/f"context_{seed}.pt")["context"].to(device)


def make_train(seed,condition):
    p,par=setup_data()
    h=load_context(seed)
    d=materialize(p,par,"fit",h)
    d4=[p["d4"][k].cuda() for k in ("node_gather","edge_gather","R","nematic_sign")]
    assert len(d["nx"])==608*48
    def make():
        return Fine(p["ls"],p["ld"],condition).cuda()
    def obj(net,idx,gi):
        ng,eg,rot,ns=[tab.index_select(0,gi).squeeze(0) for tab in d4]
        nx=d["nx"][idx][:,ng].float()
        ex=d["ex"][idx][:,eg].float()
        ys=d["ystep"][idx][:,eg]
        yd=d["yd"][idx][:,eg].float()
        # Re-express the local patch in D4 coordinates. The coarse context remains a global code.
        with torch.amp.autocast("cuda",enabled=False):
            nx[:,:,2:4]=nx[:,:,2:4] @ rot.T
            ex[:,:,16:18]*=ns
        logits,dn,del_h=net(nx,ex,d["ctx"][idx])
        return survival_coupled_loss(logits,dn,del_h,ys,yd,ex[:,:,0]>.5)[0]
    return make,obj,p,par,h


def batches(gen):
    idx=torch.randperm(608*48,device="cuda",generator=gen)
    g=torch.randint(8,(len(idx)//BS,),device="cuda",generator=gen)
    return list(zip(idx.split(BS),g.split(1)))


def bench(seed):
    make,objective,*_=make_train(seed,True)
    gen=torch.Generator(device="cuda").manual_seed(seed*997+13)
    return benchmark(make,objective,batches(gen),LR,warm=8,reps=36)


@torch.no_grad()
def logits(net,d,center,bs=256):
    net.eval()
    out=[]
    for st in range(0,len(d["nx"]),bs):
        sl=slice(st,st+bs)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            raw,_,_=net(d["nx"][sl].float(),d["ex"][sl].float(),d["ctx"][sl])
        out.append(survival_prob_and_logit(raw[:,center,:])[1])
    return torch.cat(out)


def center_data(d,center):
    active=d["ex"][:,center,0]>.5
    labels=d["ystep"][:,center]>0
    base=d["ex"][:,center,5].float()
    return active,labels,base


def stats(y,z,thr=None):
    # Continuous decisions at a common logit. All ties enter together.
    y=y.astype(np.int64)
    idx=np.argsort(-z,kind="stable")
    ordered=z[idx]
    end=np.r_[np.flatnonzero(ordered[1:]!=ordered[:-1]),len(y)-1]
    tp=np.cumsum(y[idx])[end]
    pos=y.sum()
    pr=float((np.diff(tp,prepend=0)*(tp/(end+1))).sum()/max(pos,1))
    if thr is None:
        k=int((2*tp/(end+1+pos)).argmax())
        thr=float(ordered[end[k]])
    pred=z>=thr
    return dict(n=len(y),pos=int(pos),threshold=thr,pr=pr,
                f1=float(2*y[pred].sum()/max(int(pred.sum()+pos),1)),
                nll=float((np.logaddexp(0.,z.astype(np.float64))-y*z).mean()))


def calibrate(y,z):
    # Validation-only Platt fit, with positive logit slope and backtracking.
    y=y.astype(np.float64)
    z=z.astype(np.float64)
    X=np.stack((z,np.ones_like(z)),1)
    ab=np.array([1.,0.])
    def nll(x):
        v=X@x
        return np.sum(np.logaddexp(0,v)-v*y)
    for _ in range(24):
        p=1/(1+np.exp(-np.clip(X@ab,-50,50)))
        grad=X.T@(p-y)
        hess=X.T@((p*(1-p))[:,None]*X)
        delta=np.linalg.solve(hess+1e-10*np.eye(2),grad)
        if np.max(np.abs(delta))<1e-9:
            break
        factor=1.
        loss=nll(ab)
        while factor>1e-6 and (not .05<(ab-factor*delta)[0]<20. or nll(ab-factor*delta)>loss):
            factor*=.5
        if factor<=1e-6:
            break
        ab-=factor*delta
    scaled=(ab[0]*z+ab[1]).astype(np.float32)
    return dict(scale=float(ab[0]),bias=float(ab[1]),**stats(y,scaled))


def recover(arm,seed,dest,graph):
    """Recover only the original eight checkpoints, checking development PR against the log."""
    started=now()
    original=read_json(W/"records/fm-fit/queue.json")
    job=next(j for j in original["jobs"] if j["arm"]==arm and j["seed"]==seed)
    assert job["status"]=="failed" and job["error"]=="NameError"
    log=(W/"logs"/(job["worker"]+".log")).read_text()
    assert "name 'save_json' is not defined" in log
    lines=[line.split() for line in log.splitlines() if line.startswith(f"{arm} {seed} ")]
    assert [int(v[2]) for v in lines]==list(range(3,19,3))
    history=[[int(v[2]),float(v[6])] for v in lines]
    best_ep,best_pr=max(history,key=lambda v:v[1])
    before=digest(dest)
    p,par=setup_data()
    ctx=load_context(seed)
    net=Fine(p["ls"],p["ld"],arm=="FC")
    net.load_state_dict(pack(dest))
    net=net.cuda().eval()
    center=torch.where(p["center_bond_mask"])[0].cuda()
    dev=materialize(p,par,"dev",ctx)
    m,y,_=center_data(dev,center)
    pr=stats(y[m].cpu().numpy(),logits(net,dev,center)[m].cpu().numpy())["pr"]
    assert abs(pr-best_pr)<.0001,(pr,best_pr)
    del dev
    cal=materialize(p,par,"cal",ctx)
    m,y,base=center_data(cal,center)
    yy=y[m].cpu().numpy()
    c=dict(fine=calibrate(yy,logits(net,cal,center)[m].cpu().numpy()),base=calibrate(yy,base[m].cpu().numpy()))
    assert before==digest(dest)
    save_json(S/"models"/f"{arm}_{seed}.json",c)
    return dict(arm=arm,seed=seed,params=sum(p.numel() for p in net.parameters()),calibration=c,epochs=EPOCHS,
                batch=BS,train_examples=608*48*EPOCHS,graph=graph,recovered_from=job["worker"],
                first_attempt_s=job["seconds"],recheck_dev_pr=pr,best_epoch=best_ep,dev_history=history,
                train_s=None,loss_each_3=[float(v[4]) for v in lines],weights_sha=before,wall_s=now()-started)


def train(arm,seed,graph):
    existing=S/"models"/f"{arm}_{seed}.pt"
    if existing.exists():
        if existing.with_suffix(".json").exists():
            raise FileExistsError("Model already complete")
        return recover(arm,seed,existing,graph)
    start=now()
    make,obj,p,par,ctx=make_train(seed,arm=="FC")
    net=make()
    gen=torch.Generator(device="cuda").manual_seed(seed*997+13)
    dev=materialize(p,par,"dev",ctx)
    center=torch.where(p["center_bond_mask"])[0].cuda()
    m,y,_=center_data(dev,center)
    yy=y[m].cpu().numpy()
    step=Step(net,obj,(torch.arange(BS,device="cuda"),torch.zeros(1,device="cuda",dtype=torch.long)),LR,graph=graph)
    t=now()
    best=-1.
    hist=[]
    train_s=0.
    losses=[]
    for ep in range(EPOCHS):
        net.train()
        ep_start=now()
        steps=batches(gen)
        ls=torch.empty(len(steps),device="cuda")
        for j,item in enumerate(steps):
            ls[j]=step(item,(ep+j/len(steps))/EPOCHS)
        train_s+=now()-ep_start
        losses.append(float(ls.mean()))
        if not np.isfinite(losses[-1]):
            raise RuntimeError(f"nonfinite loss: {arm} {ep}")
        if (ep+1)%3==0:
            z=logits(net,dev,center)[m].cpu().numpy()
            pr=stats(yy,z)["pr"]
            hist.append([ep+1,pr])
            if pr>best:
                best=pr
                state=cpu_state(net)
                best_ep=ep+1
            print(arm,seed,ep+1,"loss",losses[-1],"dev",pr,flush=True)
    dest=S/"models"/f"{arm}_{seed}.pt"
    torch.save(state,dest)
    net.load_state_dict(state)
    del dev,step,m,y,yy
    cal=materialize(p,par,"cal",ctx)
    m,y,base=center_data(cal,center)
    truth=y[m].cpu().numpy()
    fine=logits(net,cal,center)
    c=dict(fine=calibrate(truth,fine[m].cpu().numpy()),base=calibrate(truth,base[m].cpu().numpy()))
    save_json(S/"models"/f"{arm}_{seed}.json",c)
    return dict(arm=arm,seed=seed,params=sum(p.numel() for p in net.parameters()),calibration=c,epochs=EPOCHS,
                batch=BS,train_examples=608*48*EPOCHS,setup_s=t-start,train_s=train_s,graph=graph,
                effective_per_s=608*48*EPOCHS/train_s,best_epoch=best_ep,losses=losses,dev_history=hist,
                weights_sha=digest(dest),wall_s=now()-start)


def fitted(arm,seed,p):
    model=Fine(p["ls"],p["ld"],arm=="FC")
    model.load_state_dict(pack(S/"models"/f"{arm}_{seed}.pt"))
    return model.cuda().eval(),read_json(S/"models"/f"{arm}_{seed}.json")
