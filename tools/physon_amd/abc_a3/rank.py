"""A3 goal-conditioned action selection. No ground truth enters inference."""
import math,copy
import torch
from torch import nn
from torch.nn import functional as F
from planner import get, TRAIN
from trial import saveweight,S,digest,now,profile,RECORD,read

GOALS=tuple((early,late,t,p) for early in (0,1) for late in (0,1) for t in (.015,.040,.080) for p in (.05,.30))
G=len(GOALS)


def goal_vectors(device):
    goals=torch.tensor(GOALS,device=device)
    a,b=goals[:,:2].long().T
    te=F.one_hot(a,2).float()*.012+.001
    tl=F.one_hot(b,2).float()*(goals[:,2:3]-.01)+.01
    return torch.cat([te/.014,tl/.04,goals[:,3:4],F.one_hot(b,2).float()],1)


def objective(y,g):
    estimate=y[:,None,:,:4]/y.new_tensor([.014,.014,.040,.040])
    e=(estimate-g[None,:,None,:4]).abs().sum(-1)
    damage=(y[:,None,:,4:6]*g[None,:,None,5:7]).sum(-1)
    return .25*e+damage*g[None,:,None,4]/64.,e*.25,damage


def tokens(book,mode):
    ctx=book["context"]
    y=book["a2"]
    target=goal_vectors(y.device)
    forecast=objective(y,target)[0]
    signal=y/y.new_tensor([.014,.014,.04,.04,64.,64.,96.])
    if mode=="blind":
        signal=torch.zeros_like(signal)
        forecast=torch.zeros_like(forecast)
    proposal=torch.cat([signal[:,None].expand(-1,G,-1,-1),forecast[...,None]],-1)
    return (ctx.repeat_interleave(G,0),target.repeat(len(ctx),1),proposal.flatten(0,1))


class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))

    def forward(self,x):
        n,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(n,t,3,4,d//4).transpose(1,3).unbind(2)
        y=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(n,t,d)
        x=x+self.out(y)
        return x+self.ff(x)



class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Linear(24,48)
        self.goal=nn.Linear(7,48)
        self.model=nn.Linear(8,48)
        self.seq=nn.Parameter(.20*torch.randn(4,48))
        self.net=nn.Sequential(Block(48),Block(48),nn.LayerNorm(48))
        self.project=nn.Linear(48,1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self,ctx,target,candidates):
        z=torch.cat((self.state(ctx)[:,None],self.goal(target)[:,None],self.model(candidates)+self.seq),1)
        return candidates[:,:,7]+.20*self.project(self.net(z)[:,2:]).squeeze(-1)


def loss(y,true):
    err=y-true
    a=F.smooth_l1_loss(err-err.mean(-1,keepdim=True),torch.zeros_like(y),beta=.07)
    b=-(F.softmax(-true/.05,-1)*F.log_softmax(-y/.08,-1)).sum(-1).mean()
    return a+.03*b


def train(seed,bench=False):
    tic=now()
    fit=get("fit",TRAIN,seed);dev=get("dev",64,seed)
    io=now()-tic
    truth=[objective(data["ref"],goal_vectors("cuda"))[0].flatten(0,1) for data in (fit,dev)]
    files={};hist=[];best={};trials=[]
    for arm in ("rank","blind"):
        data=tokens(fit,arm);valid=tokens(dev,arm)
        def init():
            torch.manual_seed(81000+seed)
            model=Ranker().cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.0014,fused=True,weight_decay=.01)
            return model,opt
        def step(ids):
            opt.zero_grad(set_to_none=True)
            y=model(*[d[ids] for d in data])
            l=loss(y,truth[0][ids])
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            return l.detach()
        if bench:
            for bs in (128,256,512,1024):
                model,opt=init()
                order=torch.randperm(len(data[0]),device="cuda").split(bs)
                trials.append(profile(lambda i:step(order[i]),bs,bs,3,9))
            return dict(trials=trials,batch=max(trials,key=lambda r:r["rate"])["batch"],work_units=sum(r["valid_cases"] for r in trials),io_s=io)
        bs=read(RECORD/"a-speed/speed_101.json")["result"]["batch"]
        model,opt=init()
        gen=torch.Generator(device="cuda").manual_seed(seed+477000)
        epochs=40
        least=float("inf")
        for epoch in range(epochs):
            t=now()
            opt.param_groups[0]["lr"]=.0014*(.10+.90*math.cos(epoch/epochs*math.pi/2)**2)
            order=torch.randperm(len(data[0]),device="cuda",generator=gen).split(bs)
            l=torch.stack([step(idx) for idx in order]).mean()
            with torch.no_grad():
                pred=model(*valid)
                value=loss(pred,truth[1])
                pick=pred.argmin(1,keepdim=True)
                regret=(truth[1].gather(1,pick).squeeze(1)-truth[1].amin(1)).mean()
            assert torch.isfinite(value+l+regret)
            if float(regret)<least:
                least=float(regret)
                best[arm]=dict(epoch=epoch+1,regret=least)
                state=copy.deepcopy(model.state_dict())
            hist.append(dict(arm=arm,epoch=epoch+1,loss=float(l),dev=float(value),regret=float(regret),elapsed=now()-t))
        model.load_state_dict(state)
        files.update(saveweight(model,arm,seed,best[arm]))
        print(seed,arm,best[arm],flush=True)
    return dict(weights=files,best=best,batch=bs,work_units=len(data[0])*epochs*2,io_s=io,epochs=hist,
                parameters=sum(p.numel() for p in model.parameters()),total_s=now()-tic)


def trained(seed,mode,files):
    f=S/"models"/f"{mode}_{seed}.pt"
    assert digest(f)==files[f.name]
    model=Ranker()
    model.load_state_dict(torch.load(f,weights_only=True,map_location="cpu")["state"])
    return model.eval().requires_grad_(False).cuda()
