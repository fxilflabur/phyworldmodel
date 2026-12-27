"""Paired FT2 adapters. Train on frozen autonomous states, fit only on train sources."""
import copy
import torch
from torch import nn
import torch.nn.functional as F
import mechanics as M
from trial import STEPS,RECORD,prior,read,now,profile,saveweight,weight
from intervene import ACTIONS

ANCHORS=(4,12,44,104)
EPOCHS=5
LR=.00018


def expand_net(net):
    out=copy.deepcopy(net)
    layer=nn.Linear(13,32).to(net.now.weight.device)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:,:8].copy_(net.now.weight)
        layer.bias.copy_(net.now.bias)
    out.now=layer
    return out.requires_grad_(True)


def restore(model,seed,arm):
    net=expand_net(model)
    net.load_state_dict(weight(arm,seed)["state"],strict=True)
    return net.eval().requires_grad_(False)


def mixed(m,c,s,at,offset):
    # Different sources in the batch receive independent, balanced public actions.
    i=torch.arange(len(c["axis"]),device=m.device)+offset
    code=(i//4+3*(at==128))%8
    base=M.drive(m,c,s,at)
    unload=M.drive(m,c,s,at,"unload")
    a=(code%4)[:,None]
    base["eps"]=torch.where(a==1,unload["eps"],base["eps"])
    base["patch"]=((s["l"]&(a==2))|(s["r"]&(a==3)))[...,None]
    base["mask"]=torch.where((code>=4)[:,None,None],m.border,torch.ones_like(m.border)).float()
    return base


@torch.no_grad()
def windows(m,net,limits,split,size):
    assert split in ("fit","dev","bench") and size%32==0
    count=2*size*len(ANCHORS)
    store={}
    t=now()
    i=0
    for start in range(0,size,32):
        for at in STEPS:
            obs,u,c,p,truth,r=M.make(m,split,start,32,at)
            h=mixed(m,c,p,at,start)
            z=M.observe(m,net,obs,u,at)
            seq=M.P.material_sequence(m,obs,at)
            def visit(state,j):
                nonlocal i
                if j not in ANCHORS:return
                raw,st,unit=M.transition(m,c,h,net,state)
                nodes,edges=M.P.current(m,c,state["x"],state["v"],state["k"],st,unit,state["live"],state["peak"])
                action=M.features(m,c,h,state["x"],state["v"],j)
                example=dict(history=state["window"],flags=state["flags"],seq=seq,nodes=nodes,action=action,
                             initial=state["base"],edges=edges,live=state["live"],st=st,unit=unit,y0=raw,
                             true_k=truth["k"],true_c=truth["crit"])
                for k,v in example.items():
                    if k not in store:
                        dtype=torch.float16 if v.is_floating_point() and k not in ("st","true_c") else v.dtype
                        store[k]=torch.empty(count,*v.shape[1:],dtype=dtype,device=v.device)
                    store[k][i:i+32].copy_(v)
                i+=32
            M.rollout(m,c,h,z,net,limits[at],visit=visit,stop=108)
            print("cache",split,i,count,round(now()-t,2),flush=True)
    assert i==count
    return store,dict(n=count,s=now()-t,bytes=sum(v.numel()*v.element_size() for v in store.values()))


def parts(m,model,z,ids,arm):
    a={k:(v[ids].float() if v.is_floating_point() else v[ids]) for k,v in z.items()}
    local=a["action"] if arm=="act" else torch.zeros_like(a["action"])
    inp=dict(history=a["history"],forecast=a["flags"],material=a["seq"],initial=a["initial"],
             node=torch.cat((a["nodes"],local),-1),edge=a["edges"],active=a["live"],root=m.pieces(a["live"]))
    raw=model(m,inp).float()
    live=a["live"]
    st=a["st"]
    k=1.1+1.8*raw[...,0].sigmoid()
    mu=.04+.07*raw[...,1].sigmoid()
    width=.00025+.013*raw[...,3].sigmoid()
    eforce=m.scatter(((k-a["true_k"])*st*live)[...,None]*a["unit"])
    physical=(.000004+eforce.square()).sqrt().mean()*24.
    masks=live.float()
    den=masks.sum().clamp_min(1.)
    stiff=((k-a["true_k"]).square()*masks).sum()/den
    center=(((mu-a["true_c"])*50.).square()*masks).sum()/den
    event=F.binary_cross_entropy_with_logits((st-mu)/width,(st>a["true_c"]).float(),reduction="none")
    bce=(event*masks).sum()/den
    anchor=((raw-a["y0"]).square().mean(-1)*masks).sum()/den
    return torch.stack((physical,.3*stiff,.10*center,.25*bce,.025*anchor))


def update(m,model,opt,z,ids,arm):
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        terms=parts(m,model,z,ids,arm)
    terms.sum().backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),.8,error_if_nonfinite=True)
    opt.step()
    return terms.detach()


def speed(seed):
    m=M.mesh()
    net,limits=prior(m,seed)
    z,stats=windows(m,net,limits,"bench",32)
    assert z["action"].abs().sum()>0
    ids=torch.randperm(len(z["live"]),device="cuda")
    results=[]
    for bs in (8,16,32):
        model=expand_net(net)
        opt=torch.optim.AdamW(model.parameters(),lr=LR,fused=True)
        batches=ids.split(bs)
        measure=profile(lambda i:update(m,model,opt,z,batches[i],"act"),bs,bs,2,6)
        measures={k:float(sum(p.grad.norm() for p in getattr(model,k).parameters() if p.grad is not None))
                  for k in ("node_time","bond_time","cells","particles","bonds")}
        measure.update(gradients=measures)
        assert all(v>0 for v in measures.values())
        results.append(measure)
        print("train",measure,flush=True)
        del opt,model
    return dict(trials=results,batch=max(results,key=lambda r:r["rate"])["batch"],cache=stats,
                params=sum(v.numel() for v in expand_net(net).parameters()),work_units=sum(v["valid_cases"] for v in results))


def fit(seed):
    m=M.mesh()
    net,limits=prior(m,seed)
    t=now()
    bs=read(RECORD/"a-speed/speed_101.json")["result"]["batch"]
    fit,prep=windows(m,net,limits,"fit",256)
    dev,ds=windows(m,net,limits,"dev",64)
    print("memory",torch.cuda.memory_allocated()/2**20,flush=True)
    scores=[];models={}
    for arm in ("masked","act"):
        model=expand_net(net)
        opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.001,fused=True)
        generator=torch.Generator(device="cuda").manual_seed(217000+seed)
        best=float("inf")
        for e in range(EPOCHS):
            opt.param_groups[0]["lr"]=LR*(1.-.8*e/(EPOCHS-1))
            model.train()
            tic=now()
            seq=torch.randperm(len(fit["live"]),device="cuda",generator=generator)
            tr=torch.stack([update(m,model,opt,fit,j,arm) for j in seq.split(bs)]).mean(0)
            elapsed=now()-tic
            model.eval()
            with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
                valid=torch.stack([parts(m,model,dev,j,arm) for j in torch.arange(len(dev["live"]),device="cuda").split(bs)]).mean(0)
            assert torch.isfinite(tr+valid).all()
            if float(valid.sum())<best:
                best=float(valid.sum())
                snapshot=copy.deepcopy(model.state_dict())
                epoch=e+1
            print("fit",seed,arm,e+1,float(tr.sum()),float(valid.sum()),elapsed,flush=True)
            scores.append(dict(seed=seed,arm=arm,epoch=e+1,train=tr.tolist(),dev=valid.tolist(),train_s=elapsed,eval_s=now()-tic-elapsed))
        model.load_state_dict(snapshot)
        if arm=="act":assert float(model.now.weight[:,8:].norm())>0
        else:assert float(model.now.weight[:,8:].norm())==0.
        models.update(saveweight(model,arm,seed,dict(epoch=epoch,dev=best,action_norm=float(model.now.weight[:,8:].norm()))))
    return dict(weights=models,batch=bs,fit=prep,dev=ds,scores=scores,
                work_units=len(fit["live"])*2*EPOCHS,elapsed=now()-t)
