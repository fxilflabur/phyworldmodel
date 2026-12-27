"""Fixed development split, no test-time adaptation. Shared optimizer and transparent timing."""
import math
import copy
import torch
from torch.nn import functional as F
from trial import now,saveweight,RECORD,read,LINE,profile
from perception import features,World,OUT_SCALE
from bank import load

FIT=2048
DEV=128
CAL=256


def world_data(split,n):
    z=load(split,n)
    g,s=features(z["geo"],8,z["read"])
    return (g,s,z["param"].flatten(0,1),z["out"].flatten(0,1))


def world_loss(net,g,s,p,y):
    a,b=net(g,s)
    diff=(b-y)/net.scale
    material=(a-p)/.2
    # Balanced zone and action supervision. The readout forecasts conditional mean response.
    m=F.smooth_l1_loss(material,torch.zeros_like(material),beta=.22)
    out=diff.square().clamp_max(100.).mean()
    diag=diff.view(len(diff),4,4,4,4).diagonal(dim1=1,dim2=3)
    own=diag.square().clamp_max(100.).mean()
    full=m+1.2*out+.35*own
    scale=(a-p).abs().mean((0,1))
    return torch.stack([full,scale.mean()+.2*diff.abs().mean(),scale[0],scale[1],(b-y)[...,1].abs().mean(),(b-y)[...,2].abs().mean()])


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
    assert LINE=="c"
    t=now()
    sample=world_data("fit",512 if pilot else FIT)
    valid=world_data("dev",DEV)
    io=now()-t
    bs=(256,512,1024) if pilot else read(RECORD/"c-speed/speed_101.json")["result"]["batch"]
    return dict(launch("world",seed,World,world_loss,sample,valid,bs,32,.0013,pilot),prep_s=io)
