"""Full-Transformer short autonomous windows, matched starts, inputs and update budget."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
import mechanics as M
from trial import LINE, STEPS, RECORD, SEEDS, read, prior, now, profile, saveweight, digest, S
from fast import accelerate

ACTION=LINE=="a"
if ACTION:
    import commands
ARMS=("joint","single","masked") if ACTION else ("joint","detach","local")
TIMES=(8,52,72,96) if ACTION else (4,36,76,116)
TRAIN=128 if ACTION else 256
DEV=32 if ACTION else 64
EPOCHS=4
LR=.000075
PAIR=2 if ACTION else 1


def model(base,extra=None):
    obj=copy.deepcopy(base)
    extra=(9 if ACTION else 0) if extra is None else extra
    if extra:
        layer=nn.Linear(8+extra,32).cuda()
        with torch.no_grad():
            layer.weight.zero_()
            layer.weight[:,:8].copy_(base.now.weight)
            layer.bias.copy_(base.now.bias)
        obj.now=layer
    return obj.requires_grad_(True)


def load_net(base,arm,seed,manifest=None):
    path=S/"models"/f"{arm}_{seed}.pt"
    if manifest is not None:assert digest(path)==manifest[path.name]
    state=torch.load(path,map_location="cpu",weights_only=True)
    net=model(base)
    net.load_state_dict(state["state"],strict=True)
    return net.eval().requires_grad_(False)


def tensor_cells(rows,n,idx,body):
    for k,v in body.items():
        if k not in rows:
            dtype=torch.float16 if k in ("history","seq","base","unit0","old_raw") else v.dtype
            rows[k]=torch.empty(n,*v.shape[1:],dtype=dtype,device=v.device)
        rows[k].index_copy_(0,idx,v.to(rows[k].dtype))


@torch.no_grad()
def cache(m,net,limits,split,size):
    assert split in ("fit","dev","bench") and size%32==0
    tic=now()
    data={}
    length=size*len(STEPS)*len(TIMES)*PAIR
    bs=min(64,size)
    origin_count=0
    fast=accelerate(net) if bs==64 else net
    for at in STEPS:
        for start in range(0,size,bs):
            obs,u,c,params,truth,r=M.make(m,split,start,bs,at)
            seq=M.P.material_sequence(m,obs,at)
            branches=commands.training(m,c,params,at,split,start) if ACTION else [M.drive(m,c,params,at)]
            z=M.observe(m,fast,obs,u,at)
            for side,h in enumerate(branches):
                ref=M.advance_ref(m,c,r,truth,128,h)
                def visit(st,j):
                    if j not in TIMES:return
                    k=at+j
                    step=TIMES.index(j)
                    ids=PAIR*(origin_count+step*bs+torch.arange(bs,device=m.device))+side
                    frozen=M.transition(m,c,h,fast,st)[0]
                    exts=torch.stack([M.external(m,c,h,st["x"],st["v"],j+i)
                                      for i in range(4)],1)
                    live=st["live"]
                    rho=ref["first"].int()-k
                    Fref=[]
                    for i in range(4):
                        s,u0=m.geometry(ref["x"][:,j+i])
                        Fref.append(m.scatter((s*truth["k"]*(rho>i))[...,None]*u0))
                    row=dict(x=st["x"],v=st["v"],base=st["base"],window_start=st["first"]>k,
                             peak=st["peak"],haz=st["haz"],damage=st["damage"],limit=st["haz"].new_full((bs,1),limits[at]),
                             history=st["window"],seq=seq,flag=st["flags"],clock=c["clock"][:,k//4:k//4+1],
                             scale=c["scale"][:,k:k+4],velocity=c["vel"][:,k:k+4],eps=c["eps"][:,k:k+4],
                             axis=c["axis"],old_raw=frozen,force=torch.stack(Fref,1),ext=exts,
                             mask=h["mask"].expand(bs,-1,-1),true_k=truth["k"],true_c=truth["crit"],rho=rho,
                             px=ref["x"][:,j+4],pv=ref["v"][:,j+4],px0=ref["x"][:,j],pv0=ref["v"][:,j])
                    if ACTION:
                        row.update(action=torch.stack([M.features(m,c,h,st["x"],st["v"],j+i) for i in range(4)],1),
                                   off=params["off"],after=torch.full((bs,),j>=h["onset"],device=m.device,dtype=torch.bool))
                    tensor_cells(data,length,ids,row)
                M.rollout(m,c,h,z,fast,limits[at],stop=TIMES[-1]+4,visit=visit)
            origin_count+=len(TIMES)*bs
            print("WINDOW",split,at,start,origin_count*PAIR,round(now()-tic,2),flush=True)
    assert origin_count*PAIR==length
    if ACTION:
        for key in ("seq","base","off","true_k","true_c"):
            assert torch.equal(data[key][::2],data[key][1::2]),key
        early=~data["after"][::2]
        assert torch.equal(data["x"][::2][early],data["x"][1::2][early])
    assert all(torch.isfinite(t).all() for t in data.values())
    return data,dict(n=length,s=now()-tic,size=sum(v.element_size()*v.numel() for v in data.values()))


def reduce(y):
    return ((1.+y.square()).sqrt()-1.).mean()


def losses(m,net,z,ids,arm):
    a={k:(v[ids].float() if v.is_floating_point() else v[ids]) for k,v in z.items()}
    ctl=dict(clock=a["clock"],eps=a["eps"],scale=a["scale"],vel=a["velocity"],axis=a["axis"])
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        time=net.encode_frame(a["history"],a["flag"],M.FULL)
        mat=net.encode_prefix(a["seq"],M.FULL)
    x,v,peak,haz,damage=(a[k] for k in ("x","v","peak","haz","damage"))
    active=a["window_start"]
    live=active.float()
    local=0.;dynamics=0.;impulse=0.
    n=active.sum().clamp_min(1)
    for i in range(4):
        st,unit=m.geometry(x)
        node,edge=M.P.current(m,ctl,x,v,i,st,unit,active,peak)
        if ACTION:
            extra=a["action"][:,i]
            node=torch.cat((node,torch.zeros_like(extra) if arm=="masked" else extra),-1)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            y=net.transition(m,time,mat,a["base"],node,edge,active,m.pieces(active),M.FULL).float()
        stiff,dh,inc=M.decode(y,st,peak,"C")
        mag=st*stiff*live
        force=m.scatter(mag[...,None]*unit)
        # Same external vector as in rollout, expressed around the cached window start.
        ext=a["ext"][:,i]-(4.*(x-a["x"])+.6*(v-a["v"]))*a["mask"]
        vn=(v+.03*(force+ext))*(1.-.35*.03)
        x=x+.03*vn;v=vn
        target=a["force"][:,i]
        impulse=impulse+.03*(force-target)
        dynamics=dynamics+reduce((force-target)*15.)*.20
        mu=.04+.07*y[...,1].sigmoid()
        width=.00025+.013*y[...,3].sigmoid()
        end=(a["rho"]<=i+1).float()
        logits=(torch.maximum(st,peak)-mu)/width
        bce=F.binary_cross_entropy_with_logits(logits,end,reduction="none")
        per=.14*(stiff-a["true_k"]).square()+.025*((mu-a["true_c"])*50.).square()+.30*bce
        if not i:per=per+.08*(y-a["old_raw"]).square().mean(-1)
        local=local+(per*active).sum()/n
        peak=torch.maximum(peak,st)
        haz=haz+dh*active
        damage=damage+inc*active
        active=active&(haz<a["limit"])&(damage<1.)
        hard=active.float()
        if arm in ("local","detach"):
            live=hard
        else:
            prob=((a["limit"]-haz)*3.).sigmoid()
            live=hard+(prob-prob.detach())*a["window_start"]
    # Only the reference targets in this loss use future information.
    end_vel=reduce((v-a["pv"])*70.)
    end_pos=reduce((x-a["px"])*45.)
    energy=reduce((v.square().sum(-1)-a["pv"].square().sum(-1))*55.)
    motion=.5*end_vel+.12*end_pos+.16*energy+.7*reduce(impulse*100.)+.4*dynamics
    pair_loss=x.new_zeros(())
    if ACTION:
        def delta(t):return t[::2]-t[1::2]
        spatial=a["off"][::2]&a["after"][::2,None]
        err_pos=delta(x-a["px"])
        err_vel=delta(v-a["pv"])
        err_imp=delta(impulse)
        pair_loss=reduce(err_pos*spatial[...,None]*160.)+reduce(err_vel*spatial[...,None]*110.)+reduce(err_imp*spatial[...,None]*180.)
    main=local*.25+(.0 if arm=="local" else .30)*motion+(.25 if ACTION and arm!="single" else .0)*pair_loss
    # Same stopping objective in all arms.
    quality=local*.25+.30*motion+.25*pair_loss
    return torch.stack((main,quality,local*.25,motion,pair_loss))


def train_step(m,net,opt,z,idx,arm):
    opt.zero_grad(set_to_none=True)
    terms=losses(m,net,z,idx,arm)
    terms[0].backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),.6,error_if_nonfinite=True)
    opt.step()
    return terms.detach()


def permutation(count,bs,generator):
    s=torch.randperm(count//PAIR,device="cuda",generator=generator)
    if ACTION:s=torch.stack((2*s,2*s+1),1).flatten()
    return s.split(bs)


def pilot(seed):
    m=M.mesh()
    base,limits=prior(m,seed)
    z,info=cache(m,base,limits,"bench",32)
    ids=torch.arange(0,16,device="cuda")+(128 if ACTION else 96)
    evidence={};grad={};loss={}
    for arm in ARMS:
        net=model(base)
        terms=losses(m,net,z,ids,arm)
        terms[0].backward()
        groups={}
        for block in ("node_time","bond_time","cells","particles","bonds"):
            groups[block]=float(sum(p.grad.norm() for p in getattr(net,block).parameters() if p.grad is not None))
        grad[arm]=torch.cat([p.grad.flatten() for p in net.parameters()])
        assert torch.isfinite(grad[arm]).all() and min(groups.values())>0
        loss[arm]=terms.detach()
        evidence[arm]=dict(components=terms.tolist(),norms=groups)
        print(arm,evidence[arm],flush=True)
        del net,terms
    assert torch.equal(loss[ARMS[0]][1:],loss[ARMS[1]][1:])
    gap=float((grad[ARMS[0]]-grad[ARMS[1]]).abs().max())
    assert gap>0,gap
    torch.cuda.empty_cache()
    trials=[]
    for bs in (4,8,16):
        gen=torch.Generator(device="cuda").manual_seed(76001)
        seq=permutation(len(z["x"]),bs,gen)
        net=model(base)
        opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.001,fused=True)
        res=profile(lambda i:train_step(m,net,opt,z,seq[i],"joint"),bs,bs,2,6)
        trials.append(res)
        print(res,flush=True)
        del net,opt
    return dict(arms=evidence,forward_match=True,grad_gap=gap,batch=max(trials,key=lambda z:z["rate"])["batch"],
                trials=trials,cache=info,work_units=sum(q["valid_cases"] for q in trials))


def fit(seed,phase):
    start=now()
    m=M.mesh()
    base,limits=prior(m,seed)
    bs=read(RECORD/phase/"speed_101.json")["result"]["batch"]
    train,tr=cache(m,base,limits,"fit",TRAIN)
    dev,ds=cache(m,base,limits,"dev",DEV)
    weights={};rows=[];state_norm={}
    for arm in ARMS:
        net=model(base)
        opt=torch.optim.AdamW(net.parameters(),lr=LR,fused=True,weight_decay=.001)
        gen=torch.Generator(device="cuda").manual_seed(277000+seed)
        bench=read(RECORD/f"{LINE}-graph/graph_101.json")["result"]["trials"]
        use_graph=next(r["take"] for r in bench if r["arm"]==arm)
        replay=None
        best=float("inf")
        for e in range(EPOCHS):
            opt.param_groups[0]["lr"]=LR*(1.-.8*e/(EPOCHS-1))
            net.train()
            tick=now()
            seq=permutation(len(train["x"]),bs,gen)
            series=[]
            for j,ids in enumerate(seq):
                if use_graph and e==0 and j==3:
                    from graph_step import Replay
                    replay=Replay(m,net,opt,train,ids,arm)
                series.append(replay(ids) if replay is not None else train_step(m,net,opt,train,ids,arm))
            ls=torch.stack(series).mean(0)
            t=now()
            net.eval()
            with torch.no_grad():
                score=torch.stack([losses(m,net,dev,b,arm) for b in torch.arange(len(dev["x"]),device="cuda").split(bs)]).mean(0)
            assert torch.isfinite(score+ls).all()
            if score[1].item()<best:
                choice=e+1;best=score[1].item();snapshot=copy.deepcopy(net.state_dict())
            rows.append(dict(arm=arm,epoch=e+1,fit=ls.tolist(),dev=score.tolist(),train_s=t-tick,eval_s=now()-t,
                             graph=use_graph))
            print("epoch",arm,seed,e+1,round(best,6),round(now()-tick,2),flush=True)
        net.load_state_dict(snapshot)
        if ACTION:
            act=float(net.now.weight[:,8:].detach().norm())
            assert (arm=="masked")==bool(act==0.)
            state_norm[arm]=act
        weights.update(saveweight(net,arm,seed,dict(epoch=choice,dev=best)))
        del replay,net,opt,snapshot
        torch.cuda.empty_cache()
    return dict(weights=weights,activation=state_norm,batch=bs,train=tr,dev=ds,epochs=rows,
                work_units=len(train["x"])*len(ARMS)*EPOCHS,wall_s=now()-start)
