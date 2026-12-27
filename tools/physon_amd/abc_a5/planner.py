"""A5 rolling query. The second-stage attention has no access to sibling measurements."""
import torch,copy,math
from torch import nn
from torch.nn import functional as F
from trial import S,SEEDS,LINE,RECORD,read,W,now,saveweight,digest,profile
from analysis_shared import details
from scene import file
from evidence import BATCH,D,Attention
from goals import queries,objective,scaled,G

TRAIN=2048
DEV=64
CAL=128
EPOCHS=28


def load_data(split,n,seed,phase):
    assert n%BATCH==0
    hashes={r["index"]:r["sha"] for r in details(RECORD,phase) if r["split"]==split}
    assert set(hashes)==set(range(n//BATCH)),(split,n,len(hashes))
    items=[]
    for i in range(n//BATCH):
        path=file(split,i)
        assert hashes[i]==digest(path)
        saved=torch.load(path,map_location="cpu",weights_only=True)
        case=saved["results"][0 if split=="fit" else seed-101]
        if split!="fit":assert case["seed"]==seed
        items.append({**{k:v for k,v in saved.items() if k not in ("keys","results")},
                      **{k:v for k,v in case.items() if k!="seed"}})
    def cat(items):
        if isinstance(items[0],dict):return {k:cat([q[k] for q in items]) for k in items[0]}
        return torch.cat(items).cuda()
    return cat(items)


class Plan(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial=nn.Linear(28,D)
        self.desire=nn.Linear(7,D)
        self.candidate=nn.Linear(31,D)
        self.initial=nn.Sequential(Attention(),Attention(),Attention(),nn.LayerNorm(D))
        self.read=nn.Linear(D,1)
        self.seen=nn.Linear(13,D)
        self.continuation=nn.Sequential(Attention(),Attention(),nn.LayerNorm(D))
        self.delta=nn.Linear(D,1)
        for layer in (self.read,self.delta):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def first(self,scene,goals,y,initial,cost):
        sensors=torch.stack([self.spatial(scene),self.desire(goals)],1)
        actions=self.candidate(torch.cat([y,initial.repeat_interleave(3,1),cost[...,None].clamp_max(5.)],2))
        z=self.initial(torch.cat([sensors,actions],1))[:,2:]
        return z,cost+.40*self.read(z).squeeze(-1).float()

    def later(self,z,base,observed):
        n=len(z);m=z.size(1)//3
        seq=torch.cat([self.seen(observed)[:,:,None],z.view(n,m,3,D)],2).view(n*m,4,D)
        h=self.continuation(seq)
        return base+.25*self.delta(h[:,1:]).reshape(n,m*3).float()


def assemble(branch):
    # Downstream scorer statistics, including truth and future outcomes, are excluded by name.
    y=branch["y"];key=queries(y.device)
    s=branch["scene"]
    assert s.size(1)==28
    norm=torch.cat([s[:,:14],scaled(s[:,14:27]),s[:,27:]],1).clamp(-5.,5.)
    return (norm,key,scaled(y),scaled(branch["pre"]),objective(y,key)["total"]),branch["reading"]


def forward(net,first,indices):
    # First selects using only predicted paths and public targets.
    row=indices//G;goal=indices%G
    a,g,v,h,cost=first
    z,y=net.first(a[row],g[goal],v[row],h[row],cost[row,goal])
    return z,y,row,goal


def loss(net,pack,target,idx):
    (public,s)=pack
    h,y,row,goal=forward(net,public,idx)
    z=net.later(h.detach(),y.detach(),s[row])
    truth=target[row,goal]
    def score(left,right):
        err=left-right
        rank=-(F.softmax(-right/.12,1)*F.log_softmax(-left/.12,1)).sum(1)
        return F.smooth_l1_loss(err,torch.zeros_like(err),beta=.12)+.045*rank.mean()
    first=score(y,truth);later=score(z.reshape(-1,3),truth.reshape(-1,3))
    choice=y.argmin(1)
    active=z.reshape(len(z),-1,3)[torch.arange(len(z),device=y.device),choice//3].argmin(1)
    take=lambda j:truth.gather(1,j[:,None]).mean()
    return torch.stack((first+later,first,later,take(choice),take(choice//3*3+active),truth.amin(1).mean()))


def train(seed,quick=False):
    tick=now()
    def data(split,n):
        db=load_data(split,n,seed,"a-prepare")
        return assemble(db["branches"]["point"]),objective(db["actual"],queries("cuda"))["total"]
    pack,y=data("fit",TRAIN);valid,label=data("dev",DEV)
    begin=now()
    def init():
        torch.manual_seed(551700+seed)
        m=Plan().cuda()
        return m,torch.optim.AdamW(m.parameters(),lr=.001,fused=True,weight_decay=.005)
    def step(i):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):v=loss(m,pack,y,i)
        v[0].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        return v.detach()
    if quick:
        trials=[]
        for bs in (256,512,1024,2048):
            m,opt=init()
            order=torch.randperm(TRAIN*2*G,device="cuda").split(bs)
            r=profile(lambda i:step(order[i]),bs,bs,3,10)
            trials.append(r);print(bs,r["rate"],flush=True)
        return dict(trials=trials,batch=max(trials,key=lambda t:t["rate"])["batch"],io=begin-tick,
                    work_units=sum(r["valid_cases"] for r in trials))
    bs=read(RECORD/"a-speed/speed_101.json")["result"]["batch"]
    m,opt=init()
    rng=torch.Generator(device="cuda").manual_seed(seed+917824)
    rows=[];best=1000.
    for epoch in range(EPOCHS):
        t=now()
        opt.param_groups[0]["lr"]=.0012*min(1.,(epoch+1)/3)*(.09+.91*math.cos(.5*math.pi*epoch/EPOCHS)**2)
        m.train()
        order=torch.randperm(TRAIN*2*G,device="cuda",generator=rng).split(bs)
        average=torch.stack([step(ids) for ids in order]).mean(0)
        mid=now();m.eval()
        with torch.no_grad():
            dev=torch.stack([loss(m,valid,label,i) for i in torch.arange(DEV*2*G,device="cuda").split(512)]).mean(0)
        assert torch.isfinite(dev+average).all()
        criterion=float(dev[3:5].mean())
        if criterion<best:
            best=criterion;checkpoint=copy.deepcopy(m.state_dict());chosen=epoch+1
        rows.append(dict(epoch=epoch+1,train=average.tolist(),dev=dev.tolist(),fit_s=mid-t,valid_s=now()-mid))
        if epoch%4==0:print(epoch,seed,best,flush=True)
    m.load_state_dict(checkpoint)
    files=saveweight(m,"plan",seed,dict(cost=best,epoch=chosen))
    return dict(weights=files,epochs=rows,best=best,chosen=chosen,batch=bs,io=begin-tick,wall_s=now()-tick,
                parameters=sum(p.numel() for p in m.parameters()),work_units=TRAIN*2*G*EPOCHS)


def load_plan(seed,manifest):
    path=(S/"models" if LINE=="a" else W.parents[1]/"inherited")/f"plan_{seed}.pt"
    assert digest(path)==manifest[path.name]
    m=Plan()
    m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"],strict=True)
    return m.eval().requires_grad_(False).cuda()
