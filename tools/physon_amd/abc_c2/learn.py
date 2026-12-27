"""Read observed load histories only. Virtual tensile sweeps supervise fitting, never inference."""
import copy
import torch
import numpy as np
from trial import RECORD,read,saveweight,profile,now
from plate import Plate
import teacher
from student import Learner,ARMS,subset,loss

EPOCHS=14
RATE=.0025


def start():
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False


def init(seed):
    torch.manual_seed(seed)
    return Learner().cuda()


def data(m,split,n):
    assert split in ("fit","dev","bench")
    v,t=teacher.observe(m,split,0,n)
    y=teacher.labels(t)
    assert torch.all(y[:,:,1:]<=y[:,:,:-1]+1.e-6)
    return v,y


def update(net,opt,m,v,y,ids,arm):
    opt.zero_grad(set_to_none=True)
    ls=loss(m,net,subset(v,ids),y[ids],arm)
    ls.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return ls.detach()


def speed(seed):
    start()
    m=Plate()
    x,y=data(m,"bench",512)
    net=init(seed)
    ids=torch.arange(36,device=m.device)
    v=subset(x,ids)
    with torch.no_grad():
        fake=dict(v,force=v["force"]+.4)
        guard={}
        for arm in ARMS:
            a=net(m,v,arm)["table"]
            b=net(m,fake,arm)["table"]
            assert torch.equal(a,b)==(arm!="sensor")
            if arm in ("peak","command"):
                assert torch.equal(a[4],a[5])
            guard[arm]=float((a-b).abs().max())
        try:net(m,dict(v,law=1),"sensor")
        except AssertionError:pass
        else:raise ValueError("accepted private parameter")
        # A synthetic arity-only extrapolation does not draw any held-out source.
        other=Plate(12)
        dummy={k:z[:6] for k,z in v.items()}
        dummy["live"]=torch.ones(6,other.e,dtype=torch.bool,device=m.device)
        dummy["r"]=torch.zeros(6,32,other.e,device=m.device)
        assert net(other,dummy,"sensor")["table"].shape==(6,other.e,9,2)
    loss(m,net,v,y[ids],"sensor").backward()
    grads={b:float(sum(p.grad.norm() for p in getattr(net.net,b).parameters() if p.grad is not None))
           for b in ("node_time","bond_time","now","cells","particles","bonds")}
    assert min(grads.values())>0
    perm=torch.randperm(len(y),device=m.device)
    trials=[]
    for bs in (64,128,256,384):
        net=init(seed)
        opt=torch.optim.AdamW(net.parameters(),lr=RATE,fused=True)
        seq=perm.split(bs)
        res=profile(lambda i:update(net,opt,m,x,y,seq[i],"sensor"),bs,bs,2,6)
        print("speed",res,flush=True)
        trials.append(res)
        del opt
    return dict(guard=guard,nparams=sum(p.numel() for p in net.parameters()),gradients=grads,
                trials=trials,batch=max(trials,key=lambda z:z["rate"])["batch"],
                work_units=sum(z["valid_cases"] for z in trials))


def fit(seed):
    start()
    m=Plate()
    begin=now()
    fit_x,fit_y=data(m,"fit",512)
    val_x,val_y=data(m,"dev",64)
    b=read(RECORD/"c-traincheck/speed_101.json")["result"]["batch"]
    assert len(fit_y)%b==0
    weights={};stats=[];prep=now()-begin
    for arm in ARMS:
        net=init(seed)
        opt=torch.optim.AdamW(net.parameters(),lr=RATE,fused=True,weight_decay=.001)
        gen=torch.Generator(device="cuda").manual_seed(seed+539000)
        best=float("inf")
        for epoch in range(EPOCHS):
            opt.param_groups[0]["lr"]=RATE*(1.-.93*epoch/(EPOCHS-1))
            start_time=now()
            net.train()
            seq=torch.randperm(len(fit_y),generator=gen,device=m.device).split(b)
            value=torch.stack([update(net,opt,m,fit_x,fit_y,j,arm) for j in seq]).mean()
            end=now()
            net.eval()
            with torch.no_grad():
                val=torch.stack([loss(m,net,subset(val_x,j),val_y[j],arm)*len(j)
                     for j in torch.arange(len(val_y),device=m.device).split(b)]).sum()/len(val_y)
            assert torch.isfinite(val+value)
            if val.item()<best:
                snapshot=copy.deepcopy(net.state_dict())
                choice=epoch+1
                best=val.item()
            stats.append(dict(arm=arm,epoch=epoch+1,fit=value.item(),dev=val.item(),train_s=end-start_time,eval_s=now()-end))
        net.load_state_dict(snapshot)
        weights.update(saveweight(net,arm,seed,dict(selected=choice,dev=best)))
        print(seed,arm,choice,best,flush=True)
        del net,opt,snapshot
    return dict(weights=weights,batch=b,epochs=stats,prep_s=prep,work_units=len(fit_y)*len(ARMS)*EPOCHS,wall_s=now()-begin)
