"""Matched point and distributional Transformers. Offline labels stay in the loss function."""
import copy,math,torch
from torch.nn import functional as F
from bank import load
from trial import S,RECORD,read,now,profile,saveweight
from belief import Material,empirical_cdf,public_inputs
from atlas import load_atlas,hashes

EPOCHS=20
SIZE=4096
DEV=256


def dataset(split,n):
    z=load(split,n)
    g,s,geo=public_inputs(z["geo"],z["read"],8)
    y=z["out"].flatten(0,1)
    assert y.shape[1]==16
    return (g,s,z["param"].flatten(0,1),y),[(i,(geo==i).nonzero().flatten()) for i in torch.unique(geo).tolist()]


def loss(m,tape,g,s,p,y,point):
    a=m.posterior(g,s)
    response,anchor,sd=m.forecast(g,a,tape,not point)
    diff=(response-y)/m.scale
    param=(a[1]-p)/.2
    truth=empirical_cdf(p,m.cuts)
    crps=(truth-a[3]).square().mean()
    force=(response-y)[...,1].abs().mean()
    material=(a[1]-p).abs().mean()
    # Extra emphasis on the loaded band; no task labels are ever consumed by the encoder.
    loaded=diff.view(len(diff),4,4,4,4).diagonal(dim1=1,dim2=3)
    dynamics=diff.square().mean()+.45*loaded.square().mean()
    cost=dynamics+.35*param.square().mean()+(0. if point else 5.)*crps
    dev=material+1.5*force+(0. if point else crps)
    return torch.stack((cost,dev,crps,material,force,(anchor-y)[...,1].abs().mean()))


def gather(data,idx):
    return [x[idx] for x in data]


def prepare(data,bs,generator):
    vals,groups=data
    def shuffle(ix):
        return ix[torch.randperm(len(ix),generator=generator,device="cuda")]
    batches=[(i,x) for i,ids in groups for x in shuffle(ids).split(bs)]
    order=torch.randperm(len(batches),generator=generator,device="cuda").tolist()
    return [batches[i] for i in order]


def train(seed,pilot=False):
    ti=now()
    tape=load_atlas(hashes())[:,:,:16].contiguous()
    db=dataset("fit",2048 if pilot else SIZE)
    valid,groups=dataset("dev",DEV)
    io=now()-ti
    checks=[];rows=[];models={};chosen={}
    def build():
        torch.manual_seed(2148000+seed)
        net=Material().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.00075,fused=True,weight_decay=.004)
        return net,opt
    def update(batch):
        i,ix=batch
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda",dtype=torch.bfloat16):
            terms=loss(net,tape[i],*gather(db[0],ix),point)
        terms[0].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return terms.detach()
    @torch.no_grad()
    def evaluate():
        net.eval()
        values=[]
        for i,ids in groups:
            for ix in ids.split(1024):
                values.append(loss(net,tape[i],*gather(valid,ix),point)*len(ix))
        return torch.stack(values).sum(0)/len(valid[0])
    if pilot:
        point=False
        for bs in (256,512,1024,2048):
            net,opt=build()
            runs=[x for x in prepare(db,bs,torch.Generator(device="cuda").manual_seed(seed+10)) if len(x[1])==bs]
            timing=profile(lambda j:update(runs[j]),bs,bs,4,12)
            result=evaluate()
            assert result.isfinite().all()
            checks.append(dict(**timing,dev=result.tolist()))
            print(bs,timing["rate"],result.tolist(),flush=True)
        return dict(trials=checks,batch=max(checks,key=lambda x:x["rate"])["batch"],io_s=io,work_units=sum(r["valid_cases"] for r in checks))
    bs=read(RECORD/"c-learn/pilot_101.json")["result"]["batch"]
    for label in ("posterior","point"):
        point=label=="point"
        net,opt=build();best=float("inf")
        gen=torch.Generator(device="cuda").manual_seed(seed+17622)
        for epoch in range(EPOCHS):
            t=now()
            opt.param_groups[0]["lr"]=.00085*min(1.,(epoch+1)/3)*(.11+.89*math.cos(epoch/EPOCHS*math.pi/2)**2)
            net.train()
            lossval=[]
            for batch in prepare(db,bs,gen):lossval.append(update(batch)*len(batch[1]))
            avg=torch.stack(lossval).sum(0)/len(db[0][0])
            mid=now()
            dev=evaluate()
            assert (avg+dev).isfinite().all()
            rows.append(dict(label=label,epoch=epoch+1,fit=avg.tolist(),dev=dev.tolist(),train_s=mid-t,dev_s=now()-mid))
            if float(dev[1])<best:
                best=float(dev[1]);snap=copy.deepcopy(net.state_dict());pick=epoch+1
            if epoch%3==0:print(label,seed,epoch+1,round(now()-t,2),[round(v,6) for v in dev.tolist()],flush=True)
        net.load_state_dict(snap)
        chosen[label]=dict(dev=best,epoch=pick)
        models.update(saveweight(net,label,seed,chosen[label]))
    return dict(batch=bs,weights=models,best=chosen,epochs=rows,wall_s=now()-ti,io_s=io,
                parameters=sum(x.numel() for x in net.parameters()),work_units=2*SIZE*37*EPOCHS)
