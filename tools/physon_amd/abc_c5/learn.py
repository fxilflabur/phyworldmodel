"""C5 estimates a binary hidden threshold regime. No post-action labels or branch identity as input."""
import torch,math,copy
from torch.nn import functional as F
from trial import saveweight,now,profile,SEEDS,read,RECORD,S,digest
from evidence import BATCH,Reader,prob
from prepare import cache
from analysis_shared import details

TRAIN=4096
DEV=256
CAL=256
EPOCHS=34


def load(split,n,seed):
    assert n%BATCH==0 and seed in SEEDS
    parts=[]
    where="c-prepare" if split in ("fit","dev","cal") else "c-holdout"
    seen={r["shard"]:r["sha"] for r in details(RECORD,where) if r["split"]==split}
    assert len(seen)==n//BATCH
    for i in range(n//BATCH):
        p=cache(split,i)
        assert digest(p)==seen[i]
        q=torch.load(p,weights_only=True,map_location="cpu")
        k=0 if split=="fit" else q["seeds"].index(seed)
        parts.append(q["values"][k])
    return {k:torch.cat([z[k] for z in parts]).cuda() for k in parts[0]}


def loss(net,x,index):
    logits=net(x["h"][index],x["context"][index])
    target=x["label"][index]
    p=logits.sigmoid()
    log=F.binary_cross_entropy_with_logits(logits,target)
    mse=(p-target).square().mean()
    return torch.stack((log+mse,log,mse,((p>.5)==(target>.5)).float().mean()))


def train(seed,quick=False):
    tic=now()
    data=load("fit",TRAIN,seed)
    dev=load("dev",DEV,seed)
    start=now()
    def initialize():
        torch.manual_seed(9751500+seed)
        model=Reader().cuda()
        return model,torch.optim.AdamW(model.parameters(),lr=.0012,fused=True,weight_decay=.007)
    def update(ids):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):v=loss(net,data,ids)
        v[0].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return v.detach()
    if quick:
        trials=[]
        for bs in (64,128,256,512):
            net,opt=initialize()
            order=torch.randperm(len(data["h"]),device="cuda").split(bs)
            row=profile(lambda i:update(order[i]),bs,bs,3,10)
            print(bs,row["rate"],flush=True);trials.append(row)
        return dict(io_s=start-tic,trials=trials,batch=max(trials,key=lambda z:z["rate"])["batch"],
                    work_units=sum(t["valid_cases"] for t in trials))
    bs=read(RECORD/"c-speed/speed_101.json")["result"]["batch"]
    net,opt=initialize()
    gen=torch.Generator(device="cuda").manual_seed(seed+97625)
    rows=[];best=9.
    for e in range(EPOCHS):
        tick=now()
        opt.param_groups[0]["lr"]=.0014*min(1.,(e+1)/3)*(.07+.93*math.cos(.5*math.pi*e/EPOCHS)**2)
        net.train()
        order=torch.randperm(len(data["h"]),generator=gen,device="cuda").split(bs)
        train=torch.stack([update(ix) for ix in order]).mean(0)
        mid=now();net.eval()
        with torch.no_grad():valid=loss(net,dev,slice(None))
        assert torch.isfinite(train+valid).all()
        if float(valid[2])<best:
            best=float(valid[2]);choice=e+1;state=copy.deepcopy(net.state_dict())
        rows.append(dict(epoch=e+1,loss=train.tolist(),dev=valid.tolist(),training_s=mid-tick,valid_s=now()-mid))
        if e%6==0:print(seed,e+1,round(best,6),valid.tolist(),flush=True)
    net.load_state_dict(state)
    weights=saveweight(net,"reader",seed,dict(dev=best,epoch=choice))
    return dict(batch=bs,weights=weights,best=best,chosen=choice,epochs=rows,io_s=start-tic,wall_s=now()-tic,
                parameters=sum(x.numel() for x in net.parameters()),work_units=TRAIN*2*EPOCHS)


def files():
    return {k:v for row in details(RECORD,"c-fit") for k,v in row["weights"].items()}


def network(seed,manifest):
    net=Reader()
    path=S/"models"/f"reader_{seed}.pt"
    assert digest(path)==manifest[path.name]
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"],strict=True)
    return net.eval().requires_grad_(False).cuda()
