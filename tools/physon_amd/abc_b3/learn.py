"""B3: two independently trained endpoint-attention decoders. No soft event gradients."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
import mechanics as M
from trial import LINE, STEPS, RECORD, SEEDS, read, prior, now, profile, saveweight, digest, S
from fast import accelerate


ARMS=("split","tied")
TRAIN=256
DEV=64
EPOCHS=5
PAIR=1
TIMES=(4,36,76,116)
LR=.00012


class Dual(nn.Module):
    def __init__(self,k,e):
        super().__init__()
        self.k=k
        self.e=e

    def forward(self,*args):
        a=self.k(*args)
        b=self.e(*args)
        return torch.cat((a[...,:1],b[...,1:]),-1)


def model(base,arm):
    net=copy.deepcopy(base)
    if arm=="split":
        net.bonds=Dual(net.bonds,copy.deepcopy(net.bonds))
        assert not ({t.data_ptr() for t in net.bonds.k.parameters()}&{t.data_ptr() for t in net.bonds.e.parameters()})
    net.bonds.requires_grad_(True)
    assert all((name.startswith("bonds."))==param.requires_grad for name,param in net.named_parameters())
    return net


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
            branches=[M.drive(m,c,params,at)]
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
                             mask=h["mask"].expand(bs,-1,-1),true_k=truth["k"],true_c=truth["crit"],rho=rho,target_damage=ref["damage"][:,j//4+1],
                             px=ref["x"][:,j+4],pv=ref["v"][:,j+4],px0=ref["x"][:,j],pv0=ref["v"][:,j])
                    tensor_cells(data,length,ids,row)
                M.rollout(m,c,h,z,fast,limits[at],stop=TIMES[-1]+4,visit=visit)
            origin_count+=len(TIMES)*bs
            print("WINDOW",split,at,start,origin_count*PAIR,round(now()-tic,2),flush=True)
    assert origin_count*PAIR==length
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
    local=0.;event=0.;dynamics=0.;impulse=0.
    n=active.sum().clamp_min(1)
    for i in range(4):
        st,unit=m.geometry(x)
        node,edge=M.P.current(m,ctl,x,v,i,st,unit,active,peak)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            y=net.transition(m,time,mat,a["base"],node.detach(),edge.detach(),active,m.pieces(active),M.FULL).float()
        stiff,dh,inc=M.decode(y,st.detach(),peak,"C")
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
        logits=(torch.maximum(st.detach(),peak)-mu)/width
        bce=F.binary_cross_entropy_with_logits(logits,end,reduction="none")
        anchor=(y-a["old_raw"]).square() if i==0 else y*0.
        per=.11*(stiff-a["true_k"]).square()+.014*anchor[...,0]
        local=local+(per*active).sum()/n
        peak=torch.maximum(peak,st.detach())
        haz=haz+dh*active
        damage=damage+inc*active
        event_nll=F.binary_cross_entropy_with_logits(2.5*(haz-a["limit"]),end,reduction="none")
        b=.035*((mu-a["true_c"])*50.).square()+.36*bce+.008*anchor[...,1:].mean(-1)
        # A positive example represents an event already due in this window, not an arbitrary hazard.
        event=event+((b+.6*event_nll*(1.+2.*end))*a["window_start"]).sum()/n
        active=active&(haz<a["limit"])&(damage<1.)
        live=active.float()
    # Only the reference targets in this loss use future information.
    end_vel=reduce((v-a["pv"])*70.)
    end_pos=reduce((x-a["px"])*45.)
    energy=reduce((v.square().sum(-1)-a["pv"].square().sum(-1))*55.)
    motion=.5*end_vel+.12*end_pos+.16*energy+.7*reduce(impulse*100.)+.4*dynamics

    err=(damage-a["target_damage"].float()).abs()*active*(a["rho"]>4)
    dyn=local+.78*motion
    evt=event+1.8*err.sum()/n
    return torch.stack((dyn+evt,dyn,evt,local,motion,energy))


def clip(net,arm):
    groups=(net.bonds.k,net.bonds.e) if arm=="split" else (net.bonds,)
    for head in groups:torch.nn.utils.clip_grad_norm_(head.parameters(),.6,error_if_nonfinite=True)


def train_step(m,net,opt,z,idx,arm):
    opt.zero_grad(set_to_none=True)
    terms=losses(m,net,z,idx,arm)
    terms[0].backward()
    clip(net,arm)
    opt.step()
    return terms.detach()


def permutation(count,bs,generator):
    return torch.randperm(count,device="cuda",generator=generator).split(bs)


def pilot(seed):
    m=M.mesh()
    base,limits=prior(m,seed)
    z,info=cache(m,base,limits,"bench",32)
    ix=torch.arange(96,112,device=m.device)
    net=model(base,"split")
    t=losses(m,net,z,ix,"split")
    norms={}
    for i in (1,2):
        net.zero_grad(set_to_none=True)
        t[i].backward(retain_graph=True)
        a,b=[float(sum(p.grad.norm() for p in head.parameters() if p.grad is not None))
             for head in (net.bonds.k,net.bonds.e)]
        assert (a>0 and b==0.) if i==1 else (b>0 and a==0.),(a,b)
        norms[str(i)]=[a,b]
        assert all(p.grad is None for name,p in net.named_parameters() if not name.startswith("bonds."))
    with torch.no_grad():
        tied=model(base,"tied")
        terms=losses(m,tied,z,ix,"tied")
        assert torch.equal(t,terms)
    print("gradient audit",norms,terms.tolist(),flush=True)
    del net,t, tied
    trials=[]
    for bs in (4,8,16,32):
        net=model(base,"split")
        opt=torch.optim.AdamW(net.bonds.parameters(),lr=LR,weight_decay=.001,fused=True)
        seq=permutation(len(z["x"]),bs,torch.Generator(device="cuda").manual_seed(62101))
        r=profile(lambda i:train_step(m,net,opt,z,seq[i],"split"),bs,bs,2,6)
        trials.append(r)
        print("speed",r,flush=True)
        del net,opt
        torch.cuda.empty_cache()
    return dict(isolated=True,gradients=norms,initial_match=True,terms=terms.tolist(),trials=trials,cache=info,
                batch=max(trials,key=lambda row:row["rate"])["batch"],work_units=sum(q["valid_cases"] for q in trials))


def fit(seed):
    start=now()
    m=M.mesh()
    base,limits=prior(m,seed)
    bs=read(RECORD/"b-traincheck/speed_101.json")["result"]["batch"]
    train,tr=cache(m,base,limits,"fit",TRAIN)
    dev,ds=cache(m,base,limits,"dev",DEV)
    weights={};rows=[];best={}
    for arm in ARMS:
        net=model(base,arm)
        opt=torch.optim.AdamW(net.bonds.parameters(),lr=LR,weight_decay=.001,fused=True)
        gen=torch.Generator(device="cuda").manual_seed(42271+seed)
        use_graph=next(q["take"] for q in read(RECORD/"b-graph/graph_101.json")["result"]["trials"] if q["arm"]==arm)
        replay=None;snap={}
        for e in range(EPOCHS):
            net.train();tick=now()
            opt.param_groups[0]["lr"]=LR*(1.-.75*e/(EPOCHS-1))
            series=[]
            for j,idx in enumerate(permutation(len(train["x"]),bs,gen)):
                if use_graph and e==0 and j==3:
                    from graph_step import Replay
                    replay=Replay(m,net,opt,train,idx,arm)
                series.append(replay(idx) if replay is not None else train_step(m,net,opt,train,idx,arm))
            loss=torch.stack(series).mean(0)
            t=now();net.eval()
            with torch.no_grad():
                valid=torch.stack([losses(m,net,dev,idx,arm) for idx in torch.arange(len(dev["x"]),device="cuda").split(bs)]).mean(0)
            assert torch.isfinite(loss+valid).all()
            heads={"k":(1,net.bonds.k),"e":(2,net.bonds.e)} if arm=="split" else {"tied":(0,net.bonds)}
            for name,(i,head) in heads.items():
                if name not in best or float(valid[i])<best[name]["loss"]:
                    best[name]=dict(epoch=e+1,loss=float(valid[i]))
                    snap[name]=copy.deepcopy(head)
            rows.append(dict(arm=arm,epoch=e+1,fit=loss.tolist(),dev=valid.tolist(),train_s=t-tick,eval_s=now()-t,graph=use_graph))
            print(arm,seed,e+1,best,round(now()-tick,2),flush=True)
        for name,head in snap.items():weights.update(saveweight(head,name,seed,best[name]))
        for name,p in net.named_parameters():
            if not name.startswith("bonds."):assert torch.equal(p,base.get_parameter(name)),name
        del net,opt,replay,snap
        torch.cuda.empty_cache()
    return dict(weights=weights,best=best,epochs=rows,train=tr,dev=ds,batch=bs,
                work_units=tr["n"]*len(ARMS)*EPOCHS,wall_s=now()-start)
