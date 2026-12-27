"""B5-only training. Strictly trailing observations, no labels sent to a deployed rollout."""
import copy,math
import torch
from torch import nn
from torch.nn import functional as F
import mechanics as M
from frozen import network
from trial import SEEDS,STEPS,RECORD,read,now,prior,saveweight,profile

SHORT=192
FEATURES=16
WINDOW=4
BS=64
FITS=384
EPOCHS=8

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




class Risk(nn.Module):
    """Temporal transformer per candidate. Incident live-state summaries use only its two endpoints."""
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(FEATURES,32)
        self.pos=nn.Parameter(.14*torch.randn(WINDOW,32))
        self.time=nn.Sequential(Block(32),Block(32),nn.LayerNorm(32))
        self.read=nn.Linear(32,2)

    def forward(self,h):
        z=self.time(self.inp(h.float())+self.pos)
        return self.read(z[:,-1]).float()


class Correction:
    """At each four-substep boundary, score a small active frontier, then commit now or defer."""
    def __init__(self,m,limit,mode="sample",predictor=None,threshold=1.,cap=8):
        self.m=m;self.limit=limit;self.mode=mode
        self.predictor=predictor;self.threshold=threshold;self.cap=cap
        self.history=None;self.sample=[];self.commits=None
        self.initial=None
        self.reduction=None

    def __call__(self,z,st,raw,stiff,dh,inc):
        m=self.m
        if z["k"]%4!=0:
            return stiff if self.reduction is None else stiff*(1.-self.reduction),dh,inc
        live=z["live"];a=m.s;b=m.d
        if self.initial is None:
            self.initial=m.sum_to_nodes(z["initial"].float()).clamp_min(1.)
            self.commits=st.new_zeros(len(st))
        remain=m.sum_to_nodes(live.float())
        avg=m.sum_to_nodes(live*st.abs())/remain.clamp_min(1.)
        lost=1.-remain/self.initial
        mu=.04+.07*raw[...,1].sigmoid()
        haze=(z["haz"]+dh)/self.limit
        peak=torch.maximum(st,z["peak"])
        val=(st*stiff).abs()
        eligible=live&(haze<1.)&(z["damage"]+inc<1.)
        prior=(peak/mu).clamp(0.,2.)
        urgency=prior+.33*haze+.50*val+.25*(lost[:,a]+lost[:,b])
        # Saturated histories do not need another trigger. Do not consult any future strain.
        feature=torch.stack((st*14.,peak*14.,(peak-mu)*36.,mu*15.-1.,stiff-2.,haze,z["damage"],
          raw[...,3]*.4,avg[:,a]*18.,avg[:,b]*18.,lost[:,a],lost[:,b],val*8.,prior,
          st.new_full(st.shape,(z["k"]-z["at"])/128.),st.new_full(st.shape,z["at"]/128.)),2).clamp(-4.,4.)
        state=feature.half()
        self.history=self.history[1:]+[state] if self.history is not None else [state]*WINDOW
        ix=urgency.masked_fill(~eligible,-20.).topk(SHORT,1).indices
        def gather(x):return x.gather(1,ix)
        ok=gather(eligible)
        seq=torch.stack([f.gather(1,ix[:,:,None].expand(-1,-1,FEATURES)) for f in self.history],2)
        if self.mode=="sample":
            self.sample.append((z["k"],seq,ix,ok))
            return stiff,dh,inc
        if self.mode=="explicit":
            score=gather(urgency)
        else:
            y=self.predictor(seq.flatten(0,1)).view(len(st),SHORT,2)
            score=y[:,:,0].sigmoid()
            if self.mode in ("guard","soft","hybrid"):
                score=score/(1.+.35*F.softplus(y[:,:,1]))
        if self.mode=="disabled":return stiff,dh,inc
        strength,order=score.masked_fill(~ok,-100.).topk(self.cap,1)
        fire=strength>=self.threshold
        which=ix.gather(1,order)
        if self.mode in ("soft","hybrid"):
            # A bounded, temporary reduction for the current measurement window.
            self.reduction=torch.zeros_like(stiff).scatter_(1,which,.40*strength.clamp(0.,1.))
            stiff=stiff*(1.-self.reduction)
            if self.mode=="soft":fire=torch.zeros_like(fire)
        add=torch.zeros_like(dh).scatter_(1,which,fire.float()*(self.limit+1.))
        self.commits+=fire.sum(1)
        return stiff,dh+add,inc


@torch.no_grad()
def windows(m,base,net,limits,split,size):
    assert split in ("bench","fit","dev")
    pieces=[];positive=0;total=0
    for at in STEPS:
        for start in range(0,size,BS):
            obs,u,c,p,t,r=M.make(m,split,start,BS,at)
            h=M.drive(m,c,p,at)
            observer=Correction(m,limits[at])
            z=M.observe(m,net,obs,u,at)
            pred=M.rollout(m,c,h,z,net,limits[at],correct=observer)
            if split=="bench":
                baseline=M.rollout(m,c,h,z,net,limits[at])
                M.equal(baseline,pred,("x","v","first","haz","damage"))
            ref=M.advance_ref(m,c,r,t,128,h)
            for k,seq,ix,valid in observer.sample:
                j=k-at
                target=(ref["first"]<=k+1).gather(1,ix)
                # Training labels only: measure still-supported reference impulse at this and the next three steps.
                future=0.
                for lag in range(4):
                    s,_=m.geometry(ref["x"][:,j+lag])
                    force=(s*t["k"]).abs()*(ref["first"]>k+lag)
                    future=future+force.gather(1,ix)
                label=torch.stack((target.float(),(future*2.5).clamp_max(4.),valid.float()),2)
                pieces.append((seq.flatten(0,1),label.flatten(0,1)))
            del pred,observer,ref
            print(split,at,start,flush=True)
    x,y=[torch.cat(a,0) for a in zip(*pieces)]
    assert len(x)==size*2*32*SHORT
    assert torch.isfinite(x).all() and torch.isfinite(y).all() and y[:,2].sum()>0
    return x,y


def objective(net,x,y,mode):
    prediction=net(x)
    target,support,valid=y.T
    bce=F.binary_cross_entropy_with_logits(prediction[:,0],target,reduction="none")
    estimate=F.softplus(prediction[:,1])
    aux=F.smooth_l1_loss(estimate,support,reduction="none")
    loss=bce if mode=="miss" else bce*(1.+.20*support)+.33*aux
    mae=(prediction[:,0].sigmoid()-target).abs()
    return ((torch.stack((loss,bce,aux,mae))*valid).sum(1)/valid.sum().clamp_min(1.))


def train(seed,pilot=False):
    t=now()
    m=M.mesh()
    base,limits=prior(m,seed)
    net=network(base,seed)
    x,y=windows(m,base,net,limits,"bench" if pilot else "fit",BS if pilot else FITS)
    start=now()
    def init():
        torch.manual_seed(375000+seed)
        mdl=Risk().cuda()
        return mdl,torch.optim.AdamW(mdl.parameters(),lr=.0012,fused=True,weight_decay=.003)
    def update(ix):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            z=objective(mdl,x[ix],y[ix],mode)
        z[0].backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(),1.)
        opt.step()
        return z.detach()
    if pilot:
        mode="guard";tr=[]
        for size in (4096,8192,16384,32768):
            mdl,opt=init()
            indices=torch.randperm(len(x),device="cuda").split(size)
            r=profile(lambda j:update(indices[j]),size,size,3,9)
            print(r["batch"],r["rate"],flush=True)
            tr.append(r)
        return dict(verified=True,batch=max(tr,key=lambda r:r["rate"])["batch"],trials=tr,
                    positives=float((y[:,0]*y[:,2]).sum()),eligible=int(y[:,2].sum()),work_units=sum(v["valid_cases"] for v in tr))
    bs=read(RECORD/"b-learn/pilot_101.json")["result"]["batch"]
    vx,vy=windows(m,base,net,limits,"dev",BS)
    ready=now()
    rows=[];best={};files={}
    for mode in ("miss","guard"):
        mdl,opt=init()
        g=torch.Generator(device="cuda").manual_seed(817100+seed)
        least=float("inf")
        for e in range(EPOCHS):
            tick=now()
            mdl.train()
            opt.param_groups[0]["lr"]=.0012*(1.-.88*e/EPOCHS)
            idx=torch.randperm(len(x),generator=g,device="cuda")
            loss=torch.stack([update(s) for s in idx.split(bs)]).mean(0)
            mid=now()
            mdl.eval()
            with torch.no_grad():
                valid=torch.stack([objective(mdl,vx[i:i+bs],vy[i:i+bs],mode) for i in range(0,len(vx),bs)]).mean(0)
            assert torch.isfinite(loss+valid).all()
            if float(valid[0])<least:
                least=float(valid[0]);state=copy.deepcopy(mdl.state_dict())
                best[mode]=dict(epoch=e+1,dev=least)
            rows.append(dict(mode=mode,epoch=e+1,loss=loss.tolist(),valid=valid.tolist(),train_s=mid-tick,valid_s=now()-mid))
            print(seed,mode,e+1,round(least,6),round(now()-tick,3),flush=True)
        mdl.load_state_dict(state)
        files.update(saveweight(mdl,mode,seed,best[mode]))
    return dict(weights=files,epochs=rows,best=best,preparation=ready-t,wall_s=now()-t,
                batch=bs,train_samples=len(x),positives=float((y[:,0]*y[:,2]).sum()),
                eligible=int(y[:,2].sum()),work_units=len(x)*EPOCHS*2)
