"""Five matched Transformer fits, using disjoint fit / development sources only."""
import copy
import torch
import numpy as np
import plate as P
from memory import History,ARMS,public,effective,objective
from trial import now,profile,saveweight,RECORD,read,utc

EPOCHS=8
LR=.002


def strict():
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False


def data(m,split,n):
    assert split in ("fit","dev","bench")
    x,z=P.expand(m,P.source(m,split,0,n))
    k,c=effective(x,z)
    return x,dict(k=k,crit=c)


def init(seed):
    torch.manual_seed(seed)
    net=History().cuda()
    return net


def gradient(net):
    groups={name:0. for name in ("node_time","bond_time","now","cells","particles","bonds","local")}
    for name,t in net.named_parameters():
        if t.grad is not None:
            assert torch.isfinite(t.grad).all()
            groups[name.split(".")[1] if name.startswith("net.") else "local"]+=float(t.grad.norm())
    assert min(groups.values())>0,groups
    return groups


def update(m,net,opt,x,y,ids,arm):
    opt.zero_grad(set_to_none=True)
    loss=objective(m,net,public(x,ids),public(y,ids),arm)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return loss.detach()


def pilot(seed):
    strict()
    m=P.Plate()
    x,y=data(m,"bench",144)
    net=init(seed)
    with torch.no_grad():
        ids=torch.arange(24,device="cuda")
        a=public(x,ids)
        b=public(x,ids)
        b["r"][:,:-1]=0.
        assert torch.equal(net(m,a,"current")["q"],net(m,b,"current")["q"])
        assert torch.equal(net(m,a,"command")["q"],net(m,b,"command")["q"])
        assert not torch.equal(net(m,a,"accum")["q"],net(m,b,"accum")["q"])
        clean=net(m,a,"peak")["q"]
        assert torch.allclose(clean[1],clean[3],rtol=1e-5,atol=1e-7)
        try:net(m,dict(a,q=y["k"]),"history")
        except AssertionError:pass
        else:raise ValueError("privileged field accepted")
    g={}
    for arm in ARMS:
        net.zero_grad(set_to_none=True)
        loss=objective(m,net,public(x,ids),public(y,ids),arm)
        loss.backward()
        g[arm]=gradient(net)
    trials=[]
    indices=torch.randperm(len(x["r"]),device="cuda")
    for bs in (64,128,256,384):
        net=init(seed)
        opt=torch.optim.AdamW(net.parameters(),lr=LR,fused=True)
        parts=indices.split(bs)
        out=profile(lambda i:update(m,net,opt,x,y,parts[i],"accum"),bs,bs,2,6)
        trials.append(out)
        print(out,flush=True)
        del opt,net
    choice=max(trials,key=lambda v:v["rate"])["batch"]
    return dict(gradients=g,weights=sum(p.numel() for p in init(seed).parameters()),
                trials=trials,batch=choice,arm_count=len(ARMS),isolation=True,work_units=sum(v["valid_cases"] for v in trials))


def fit(seed):
    strict()
    m=P.Plate()
    start=now()
    b=read(RECORD/"c-speed3/speed_101.json")["result"]["batch"]
    tx,ty=data(m,"fit",512)
    vx,vy=data(m,"dev",64)
    n=len(tx["live"])
    assert n%b==0 and len(vx["live"])%b==0
    prep=now()-start
    scores=[];weights={}
    for arm in ARMS:
        net=init(seed)
        opt=torch.optim.AdamW(net.parameters(),lr=LR,fused=True,weight_decay=.001)
        gen=torch.Generator(device="cuda").manual_seed(73000+seed)
        best=float("inf")
        for epoch in range(EPOCHS):
            opt.param_groups[0]["lr"]=LR*(1-.85*epoch/(EPOCHS-1))
            before=now()
            net.train()
            seq=torch.randperm(n,generator=gen,device="cuda").split(b)
            losses=torch.stack([update(m,net,opt,tx,ty,idx,arm) for idx in seq])
            train_time=now()-before
            net.eval()
            with torch.no_grad():
                vals=torch.stack([objective(m,net,public(vx,idx),public(vy,idx),arm)
                                  for idx in torch.arange(len(vx["live"]),device="cuda").split(b)])
            train,dev=float(losses.mean()),float(vals.mean())
            assert np.isfinite(train+dev)
            scores.append(dict(arm=arm,epoch=epoch+1,loss=train,dev=dev,train_s=train_time,eval_s=now()-before-train_time))
            if dev<best:
                best=dev
                selected=epoch+1
                snapshot=copy.deepcopy(net.state_dict())
        net.load_state_dict(snapshot)
        weights.update(saveweight(net,arm,seed,dict(epoch=selected,dev=best)))
        print("selected",arm,seed,selected,best,flush=True)
    return dict(seed=seed,batch=b,weights=weights,scores=scores,work_units=n*len(ARMS)*EPOCHS,
                prepare=prep,wall_s=now()-start)
