"""A4 continuous candidate attention with optional in-trajectory conditionals."""
import math,copy
import torch
from torch import nn
from torch.nn import functional as F
from trial import RECORD,read,now,digest,saveweight,W,S,SEEDS
from experiment import ACTIONS,FOUR,target_file,BATCH
from objectives import Block,GOALS,G,Ranker,tokens,objective,goal_vectors
from parent import EXPECTED

SIZE=1024
DEV=64
EPOCHS=32
WIDTH=64


def get(split,n,seed,reference=False):
    assert n%64==0
    def readout(i,tag):return torch.load(target_file(split,i,tag),weights_only=True,map_location="cpu")
    vals=[readout(i,"data") for i in range(n//32)]
    def collapse(rows):
        a=torch.stack(rows)
        return a.view(-1,2,64,*a.shape[2:]).transpose(1,2).flatten(0,2).cuda()
    data={k:collapse([q[k] for q in vals]) for k in vals[0]}
    if reference:data["a2"]=collapse([readout(i,"parent")[seed-101] for i in range(len(vals))])
    return data


def setup(z):
    geo=z["ctx"]
    goals=goal_vectors(geo.device)
    known=z["elastic"]
    estimate=objective(known,goals)[0]
    outcome=known/geo.new_tensor([.014,.014,.040,.040,64.,64.,96.])
    # Compare physical readings to a prefix-matched public homogeneous forecast.
    scales=geo.new_tensor([6.]+[.03,.03,.06,.06,.03,.04,.08,.09,1.9]*2)
    feedback=((z["read"]-z["sensor"])/scales).clamp(-5.,5.)
    fields=z["sensor"]/geo.new_tensor([12.]+[1.,1.,.7,.7,1.,1.,.7,.7,2.]*2)
    truth=objective(z["ref"],goals)
    return dict(ctx=geo,goals=goals,action=z["cmd"],proxy=outcome.clamp_max(6.),nominal=estimate,
                sensor=fields,signal=feedback),truth


class Planner(nn.Module):
    def __init__(self,d=WIDTH):
        super().__init__()
        self.context=nn.Linear(24,d)
        self.mission=nn.Linear(7,d)
        self.pulse=nn.Linear(16,d)
        self.mechanics=nn.Linear(8,d)
        self.nominal=nn.Linear(19,d)
        self.encode=nn.Sequential(Block(d),Block(d),Block(d),nn.LayerNorm(d))
        self.grade=nn.Linear(d,1)
        self.measure=nn.Linear(19,d)
        self.update=nn.Sequential(Block(d),Block(d),nn.LayerNorm(d))
        self.revise=nn.Linear(d,1)
        self.register_buffer("root",torch.tensor([i for i,j in ACTIONS]))
        pos=torch.full((7,7),-1,dtype=torch.long)
        for k,(i,j) in enumerate(ACTIONS):pos[i,j]=k
        self.register_buffer("group",pos)
        self.register_buffer("take",torch.tensor([7*i+j for i,j in ACTIONS]))
        for head in (self.grade,self.revise):
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)

    def initial(self,public,row,g,plain=False):
        # No readings or future reference are accepted. Geometry and controls are public.
        assert set(public)=={"ctx","goals","action","proxy","nominal","sensor"}
        command=self.pulse(public["action"][row])
        x=torch.stack([self.context(public["ctx"][row]),self.mission(public["goals"][g])],1)
        base=public["nominal"][row,g].clamp(0.,5.)
        state=public["sensor"][row][:,self.root]
        aux=torch.cat([public["proxy"][row],base[...,None]],2)
        if plain:base=base*0.;state=state*0.;aux=aux*0.
        z=self.encode(torch.cat([x,command+self.mechanics(aux)+self.nominal(state)],1))[:,2:]
        open_cost=.65*base+.50*self.grade(z).squeeze(2).float()
        return z,open_cost

    def later(self,z,open_cost,s):
        # Different first commands form separate batch rows. There is no inter-row attention.
        n=len(z)
        slab=z[:,self.group.clamp_min(0)]*(self.group>=0)[None,:,:,None]
        updated=self.update(torch.cat([self.measure(s)[:,:,None],slab],2).flatten(0,1))
        correction=self.revise(updated[:,1:]).view(n,49)[:,self.take].float()
        return open_cost.detach()+.25*correction

    def loss(self,data,truth,ix,plain):
        r=ix//G;g=ix%G
        a=truth[0][r,g]
        z,p=self.initial({k:v for k,v in data.items() if k!="signal"},r,g,plain)
        q=self.later(z.detach(),p,data["signal"][r])
        def grade(y,t):
            dy=y-t
            val=F.smooth_l1_loss(dy-dy.mean(1,keepdim=True),torch.zeros_like(t),beta=.10)
            ce=-(F.softmax(-t/.055,1)*F.log_softmax(-y/.065,1)).sum(1).mean()
            return val+.052*ce
        def block(y):return y[:,self.group.clamp_min(0)].masked_fill((self.group<0)[None],5.).view(-1,7)
        first=grade(p,a)
        closed=grade(block(q),block(a))
        base=p.argmin(1)
        action=q.masked_fill(self.root[None]!=self.root[base][:,None],1.e4).argmin(1)
        gather=lambda y:a.gather(1,y[:,None]).mean()
        return torch.stack((first+closed,first,closed,gather(base),gather(action),a.amin(1).mean()))


@torch.no_grad()
def predecessor(z,seed):
    name=f"rank_{seed}.pt"
    f=W.parents[1]/"inherited"/name
    assert digest(f)==EXPECTED[name]
    prior=Ranker()
    prior.load_state_dict(torch.load(f,map_location="cpu",weights_only=True)["state"])
    prior=prior.eval().requires_grad_(False).cuda()
    values=tokens(dict(context=z["ctx"],a2=z["a2"]),"rank")
    chunks=[]
    for i in range(0,len(values[0]),1024):
        chunks.append(prior(*[v[i:i+1024] for v in values]))
    return torch.tensor(FOUR,device="cuda")[torch.cat(chunks).view(len(z["ctx"]),G,4).argmin(2)]


@torch.no_grad()
def run_plan(net,data,plain=False,check=False):
    scores=[];sensors=data["signal"]
    public={k:v for k,v in data.items() if k!="signal"}
    for ix in torch.arange(len(sensors)*G,device="cuda").split(512):
        r=ix//G;g=ix%G
        z,p=net.initial(public,r,g,plain)
        root=net.root[p.argmin(1)]
        active=(torch.arange(7,device="cuda")[None]==root[:,None])[...,None]
        measured=torch.where(active,sensors[r],0.)
        q=net.later(z,p,measured)
        if check:
            altered=net.later(z,p,torch.where(active,sensors[r],torch.full_like(measured,5.)))
            assert torch.equal((q-altered)*(net.root[None]==root[:,None]),torch.zeros_like(q))
        blind=net.later(z,p,measured*0.)
        wrong=net.later(z,p,torch.where(active,sensors[(r+2)%len(sensors)],0.))
        valid=net.root[None]==root[:,None]
        scores.append(torch.stack([p]+[v.masked_fill(~valid,1.e4) for v in (q,blind,wrong)],1))
    return torch.cat(scores).view(len(sensors),G,4,len(ACTIONS)).unbind(2)


def fit(seed,pilot=False):
    t=now()
    data,target=setup(get("fit",SIZE,seed))
    val,truth=setup(get("dev",DEV,seed))
    before=now()
    trials=[];weights={};rows=[];best={}
    def initialize():
        torch.manual_seed(seed+78101)
        net=Planner().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.001,fused=True,weight_decay=.004)
        return net,opt
    def step(idx):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            z=net.loss(data,target,idx,plain)
        z[0].backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return z.detach()
    if pilot:
        from trial import profile
        plain=False
        for bs in (128,256,512,1024):
            net,opt=initialize()
            seq=torch.randperm(len(data["ctx"])*G,device="cuda").split(bs)
            q=profile(lambda i:step(seq[i]),bs,bs,4,10)
            print(bs,q["rate"],flush=True)
            trials.append(q)
        run_plan(net,val,check=True)
        return dict(trials=trials,causal=True,batch=max(trials,key=lambda v:v["rate"])["batch"],
                    work_units=sum(x["valid_cases"] for x in trials))
    bs=read(RECORD/"a-learn/pilot_101.json")["result"]["batch"]
    for label in ("roll","raw"):
        net,opt=initialize()
        plain=label=="raw";low=float("inf")
        gen=torch.Generator(device="cuda").manual_seed(seed+771111)
        for epoch in range(EPOCHS):
            tick=now();net.train()
            opt.param_groups[0]["lr"]=.0011*min(1.,(epoch+1)/3)*(.09+.91*math.cos(math.pi/2*epoch/EPOCHS)**2)
            seq=torch.randperm(len(data["ctx"])*G,device="cuda",generator=gen).split(bs)
            avg=torch.stack([step(ix) for ix in seq]).mean(0)
            mid=now();net.eval()
            with torch.no_grad():
                values=torch.stack([net.loss(val,truth,i,plain) for i in torch.arange(DEV*2*G,device="cuda").split(512)]).mean(0)
            assert torch.isfinite(avg+values).all()
            score=float(values[3:5].mean())
            if score<low:
                low=score;state=copy.deepcopy(net.state_dict());best[label]=dict(epoch=epoch+1,cost=score)
            rows.append(dict(label=label,epoch=epoch+1,train_s=mid-tick,dev_s=now()-mid,
                             fit=avg.tolist(),dev=values.tolist()))
            if epoch%6==0:print(label,seed,epoch+1,best[label],flush=True)
        net.load_state_dict(state)
        weights.update(saveweight(net,label,seed,best[label]))
    return dict(batch=bs,weights=weights,best=best,epochs=rows,parameters=sum(p.numel() for p in net.parameters()),
                io_s=before-t,wall_s=now()-t,work_units=SIZE*2*G*EPOCHS*2)
