"""A4/C4 probe policy: compare zero, one and two before sensing, then price one more measurement."""
import math,copy,torch
from torch import nn
from torch.nn import functional as F
from perception import Block,PATHS
from trial import now,profile,saveweight,RECORD,read
from planning import TRAIN,DEV,load_atlas,hashes,risk_features,policy_set,model,chosen

D=48
SCALE=.065
SECOND=tuple(tuple(j for j in range(6) if j!=i) for i in range(6))


class Stopper(nn.Module):
    def __init__(self):
        super().__init__()
        self.geo=nn.Linear(4,D)
        self.task=nn.Linear(6,D)
        self.observation=nn.Linear(49,D)
        self.probe=nn.Parameter(.20*torch.randn(7,D))
        self.type=nn.Parameter(.20*torch.randn(3,D))
        self.first=nn.Linear(D,D)
        self.second=nn.Linear(D,D)
        self.net=nn.Sequential(Block(D),Block(D),Block(D),nn.LayerNorm(D))
        self.gain=nn.Linear(D,1)
        self.register_buffer("paths",torch.tensor(PATHS))
        self.register_buffer("seconds",torch.tensor(SECOND))
        nn.init.zeros_(self.gain.weight);nn.init.zeros_(self.gain.bias)

    def initial(self,g,goal,x):
        # x represents no readings at all.
        h=torch.stack([self.geo(g),self.task(goal),self.observation(x)+self.type[0]],1)
        one,two=self.paths[1:].T
        actions=self.first(self.probe[one])+self.second(self.probe[two])+self.type[1]
        inputs=torch.cat((h,actions[None].expand(len(h),-1,-1)),1)
        return self.gain(self.net(inputs)[:,3:]).squeeze(-1).float()*SCALE

    def conditional(self,g,goal,x,first):
        # x contains one previously observed gauge. Only the five remaining positions are exposed as queries.
        h=torch.stack([self.geo(g),self.task(goal),self.observation(x)+self.first(self.probe[first])],1)
        actions=self.second(self.probe[self.seconds[first]])+self.type[2]
        return self.gain(self.net(torch.cat((h,actions),1))[:,3:]).squeeze(-1).float()*SCALE


def error(policy,geo,task,x,cost):
    full=policy.initial(geo,task,x[:,0])
    one=torch.arange(6,device=geo.device).repeat(len(geo))
    last=policy.conditional(geo.repeat_interleave(6,0),task.repeat_interleave(6,0),x[:,1:].flatten(0,1),one)
    root_target=cost[:,:1]-cost[:,1:]
    step_target=(cost[:,1:7,None]-cost[:,7:].view(-1,6,5)).flatten(0,1)
    root=((full-root_target)/SCALE).square().mean()
    later=((last-step_target)/SCALE).square().mean()
    total=root+later
    return torch.stack((total,total,root,later))


def propose(before,margin,force=False):
    if force:route=before[:,6:].argmax(1)+7
    else:
        cost=before.new_tensor([1.]*6+[2.]*30)
        choices=torch.cat([torch.zeros_like(before[:,:1]),before-cost[None]*margin],1)
        route=choices.argmax(1)
    first=torch.where(route<7,route-1,(route-7)//5)
    return route,first


def update(first,after,margin,force=False):
    benefit,other=after.max(1)
    second=7+5*first+other
    if not force:second=torch.where(benefit>margin,second,1+first)
    return torch.where(first<0,0,second)


def launch(label,seed,factory,fn,train,dev,bs,epochs,lr,pilot=False):
    def initialize():
        torch.manual_seed(71200+seed)
        net=factory().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=lr,fused=True,weight_decay=.005)
        return net,opt
    def step(ids):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            z=fn(net,*[v[ids] for v in train])
        z[0].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.5)
        opt.step()
        return z.detach()
    def metrics():
        with torch.no_grad():
            parts=[]
            for j in range(0,len(dev[0]),2048):
                vals=fn(net,*[v[j:j+2048] for v in dev])
                parts.append(vals*len(dev[0][j:j+2048]))
            return torch.stack(parts).sum(0)/len(dev[0])
    if pilot:
        runs=[]
        for batch in bs:
            net,opt=initialize()
            idx=torch.randperm(len(train[0]),device="cuda").split(batch)
            assert len(idx)>=10
            result=profile(lambda i:step(idx[i]),batch,batch,3,7)
            quality=metrics()
            assert torch.isfinite(quality).all()
            runs.append(dict(**result,dev=quality.tolist()))
            print(label,runs[-1],flush=True)
        return dict(trials=runs,work_units=sum(v["valid_cases"] for v in runs),
                    batch=max(runs,key=lambda v:v["rate"])["batch"])
    net,opt=initialize()
    start=now()
    generator=torch.Generator(device="cuda").manual_seed(seed+99045)
    rows=[];best=float("inf")
    for epoch in range(epochs):
        t=now()
        eta=lr*min(1.,(epoch+1)/3)*(.12+.88*math.cos(.5*math.pi*epoch/epochs)**2)
        opt.param_groups[0]["lr"]=eta
        net.train()
        series=[]
        for ids in torch.randperm(len(train[0]),device="cuda",generator=generator).split(bs):
            series.append(step(ids))
        loss=torch.stack(series).mean(0)
        mid=now()
        net.eval()
        vals=metrics()
        assert torch.isfinite(vals+loss).all()
        if float(vals[1])<best:
            choice=epoch+1
            best=float(vals[1])
            weights=copy.deepcopy(net.state_dict())
        rows.append(dict(epoch=epoch+1,lr=eta,fit=loss.tolist(),dev=vals.tolist(),fit_s=mid-t,dev_s=now()-mid))
        if epoch%4==0:print(label,seed,epoch+1,round(now()-start,3),[round(x,6) for x in vals.tolist()],flush=True)
    net.load_state_dict(weights)
    files=saveweight(net,label,seed,dict(epoch=choice,dev=best))
    return dict(weights=files,best=best,epoch=choice,epochs=rows,work_units=len(train[0])*epochs,
                parameters=sum(p.numel() for p in net.parameters()),wall_s=now()-start,batch=bs)



def fit(seed,pilot=False):
    t=now()
    q,_=chosen()
    tape=load_atlas(hashes())
    moments=risk_features(tape)
    w=model(seed)
    data=policy_set(w,tape,moments,q,"policy",512 if pilot else TRAIN)
    dev=policy_set(w,tape,moments,q,"policydev",DEV)
    prep=now()-t
    bs=(128,256,512,1024) if pilot else read(RECORD/"j-learn/pilot_101.json")["result"]["batch"]
    return dict(launch("stop",seed,Stopper,error,data,dev,bs,25,.001,pilot),prep_s=prep)
